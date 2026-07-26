"""
data/data_loader.py
====================
Loads (or, absent real vendor credentials, synthesizes) the three
"hard data" layers of the Feature Pyramid:

    1. Traditional Layer  -- regulatory balance-sheet ratios
    2. Market Layer        -- CDS spreads, implied vol, credit spreads
    3. Macro Layer          -- system-wide stress indicators (VIX, yield curve)

Design note
-----------
In production you would swap `SyntheticMarketDataProvider` for a real
adapter (Bloomberg BQL, Refinitiv Eikon, FRED, SEC EDGAR financial
statement API) that implements the same `MarketDataProvider` interface.
Every downstream module (feature_pyramid.py, causal_discovery.py,
train.py) only depends on that interface, never on how the numbers were
produced, so the synthetic provider here is a realistic drop-in that
lets the whole pipeline run end-to-end without paid data licenses.

The synthetic generator is not just noise: it encodes a latent
"systemic stress" factor that (a) correlates across banks with
different lags (to give Granger causality something real to discover)
and (b) spikes stochastically into "crisis" regimes so the label
distribution resembles real financial contagion (rare, clustered,
preceded by a build-up rather than an instant jump).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DataConfig, FeatureDims


# --------------------------------------------------------------------------- #
# Container types
# --------------------------------------------------------------------------- #
@dataclass
class RawPanel:
    """
    A single (institutions x time x features) panel for one layer of
    the feature pyramid, plus the binary crisis label per institution
    per day (1 if that institution enters distress within the
    forecasting horizon).

    `traditional_columns`/`market_columns` name each column of the
    corresponding array IN THE ORDER THE PROVIDER ACTUALLY PRODUCED
    THEM. This matters because different providers use different
    schemas -- SyntheticMarketDataProvider emits Basel-III-named
    columns (CET1 ratio, LCR, ...), while RealBankDataProvider emits a
    substituted schema computed from FDIC's confirmed fields
    (equity_to_assets, qoq_asset_growth, ...) -- see real_data_loader
    .py's module docstring for why. Before this field existed,
    FeaturePyramidBuilder.build() hardcoded the SYNTHETIC schema's
    names unconditionally, so a real-data run silently mislabeled its
    own traditional-layer columns (e.g. calling RealBankDataProvider's
    `equity_to_assets` column "cet1_ratio" downstream, in the XAI
    module's "feature deltas by name" and now in
    models/camels_baseline.py, which needs to know exactly which
    column is the capital-adequacy proxy). Defaults to [] so old
    cached .npz panels (written before this field existed) still load;
    FeaturePyramidBuilder falls back to the historical synthetic names
    when a panel doesn't carry its own.
    """
    tickers: List[str]
    dates: pd.DatetimeIndex
    traditional: np.ndarray   # [N, T, F_trad]
    market: np.ndarray        # [N, T, F_market]
    macro: np.ndarray         # [T, F_macro]  (system-wide, shared across nodes)
    labels: np.ndarray        # [N, T] binary, 1 = distress event within horizon
    traditional_columns: List[str] = field(default_factory=list)
    market_columns: List[str] = field(default_factory=list)


class MarketDataProvider:
    """Abstract interface every concrete data provider must satisfy."""

    def load(self) -> RawPanel:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Synthetic provider
# --------------------------------------------------------------------------- #
class SyntheticMarketDataProvider(MarketDataProvider):
    """
    Generates a physically-plausible multi-bank panel driven by a latent
    systemic stress factor with bank-specific lagged loadings, so that:

      * Banks with high leverage / low capital react MORE to the shared
        stress factor (mirrors real balance-sheet fragility).
      * Contagion "flows" from a small set of highly-interconnected
        money-center banks (JPM, DB, HSBC, UBS analogues) outward with a
        lag of 1-3 days -- exactly the structure Granger causality is
        designed to recover.
      * Crisis labels are triggered when a bank's *latent* distress
        score crosses a threshold, with the label placed
        `horizon_days` BEFORE the crossing so the model is trained to
        predict the event in advance, not to detect it after the fact.
    """

    def __init__(self, cfg: DataConfig, feat_dims: FeatureDims):
        self.cfg = cfg
        self.feat_dims = feat_dims
        self.rng = np.random.default_rng(cfg.seed)

    def load(self) -> RawPanel:
        cfg = self.cfg
        n = len(cfg.tickers)
        # Total days needed = warm-up for causal window + sequence length
        # + enough history that a chronological val/test slice (or a
        # walk-forward fold) is very unlikely to land entirely in a calm
        # period with zero crisis labels.
        total_days = max(cfg.min_total_days, cfg.causal_window + cfg.sequence_length + 250)
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=total_days)
        t = total_days

        # --- Latent systemic stress factor (shared, mean-reverting + jumps) ---
        stress = self._simulate_stress_factor(t)

        # --- Per-bank fragility loadings (how exposed each bank is to SYSTEMIC stress) ---
        # A handful of "money-center" banks (first 5 tickers by convention)
        # are both more exposed AND propagate stress outward with a lag,
        # which is the causal structure we want the graph to recover.
        fragility = self.rng.uniform(0.4, 1.6, size=n)
        fragility[:5] *= 1.3  # money-center banks: higher systemic exposure
        propagation_lag = self.rng.integers(1, 4, size=n)  # 1-3 day lag

        # --- Per-bank IDIOSYNCRATIC risk factor (independent AR(1) process per node) ---
        # This is what makes "which specific bank is fragile" a real,
        # learnable, node-differentiated question rather than a rescaled
        # copy of one shared series. A bank's own idiosyncratic risk
        # driver stands in for things a systemic factor alone can't
        # explain: a concentrated deposit base, an idiosyncratic asset-
        # liability mismatch, a bad loan book, and so on.
        idiosyncratic = self._simulate_idiosyncratic_factors(n, t)

        # --- Combined per-node "true risk" driver: systemic + idiosyncratic ---
        # Both components are clipped to be non-negative before combining
        # (risk drivers, not signed returns) and idiosyncratic risk is
        # down-weighted relative to systemic risk via `idiosyncratic_weight`
        # since real contagion research finds systemic co-movement
        # typically dominates in genuine crisis episodes, with
        # idiosyncratic weakness acting as an amplifier/differentiator
        # rather than the primary driver.
        node_risk = (
            fragility[:, None] * np.clip(stress, 0, None)[None, :]
            + self.cfg.idiosyncratic_weight * np.clip(idiosyncratic, 0, None)
        )  # [N, T]

        # --- Traditional layer: regulatory ratios ---
        traditional = self._simulate_traditional(n, t, node_risk)

        # --- Market layer: CDS, vol, credit spreads ---
        market = self._simulate_market(n, t, node_risk, propagation_lag)

        # --- Macro layer: system-wide indicators (same for every node) ---
        # Deliberately driven by the SHARED stress factor only (not
        # node_risk) -- macro indicators are by definition system-wide,
        # they should not carry any single bank's idiosyncratic signature.
        macro = self._simulate_macro(t, stress)

        # --- Labels: forward-looking, per-node distress flag ---
        labels = self._simulate_labels(n, t, node_risk)

        return RawPanel(
            tickers=cfg.tickers, dates=dates,
            traditional=traditional, market=market, macro=macro, labels=labels,
            traditional_columns=["cet1_ratio", "leverage_ratio", "lcr", "nsfr", "roa", "npl_ratio"],
            market_columns=["cds_spread_bps", "equity_implied_vol", "credit_spread_bps",
                             "daily_return", "bid_ask_spread_bps"],
        )

    # ------------------------------------------------------------------ #
    def _simulate_idiosyncratic_factors(self, n: int, t: int) -> np.ndarray:
        """
        Independent, per-node mean-reverting AR(1) process (no jumps,
        unlike the shared systemic factor) representing bank-specific
        weakness that is NOT explained by system-wide stress. Kept
        simpler (no jump component) than the systemic factor because
        idiosyncratic weakness in reality tends to build up gradually
        (a slowly-souring loan book, a slowly-concentrating deposit
        base) rather than jumping discontinuously the way a market-wide
        liquidity shock does.
        """
        idio = np.zeros((n, t))
        theta, sigma = 0.02, 0.20
        for i in range(n):
            for ti in range(1, t):
                idio[i, ti] = idio[i, ti - 1] + theta * (0.0 - idio[i, ti - 1]) + self.rng.normal(0, sigma)
        return idio

    # ------------------------------------------------------------------ #
    def _simulate_stress_factor(self, t: int) -> np.ndarray:
        """Ornstein-Uhlenbeck mean reversion + Poisson stress jumps.

        Financial intuition: systemic stress is normally mean-reverting
        (markets self-correct) but punctuated by jump events (liquidity
        shocks, sovereign downgrades) that decay slowly -- exactly the
        shape of real credit-cycle stress indices like the OFR FSI.
        """
        stress = np.zeros(t)
        theta, mu, sigma = 0.03, 0.0, 0.15
        jump_prob = 0.01
        for i in range(1, t):
            shock = self.rng.normal(0, sigma)
            jump = 0.0
            if self.rng.random() < jump_prob:
                jump = self.rng.uniform(1.5, 3.5) * self.rng.choice([1, 1, 1, -1])
            stress[i] = stress[i - 1] + theta * (mu - stress[i - 1]) + shock + jump
        return stress

    def _simulate_traditional(self, n, t, node_risk) -> np.ndarray:
        """
        Columns: [CET1_ratio, leverage_ratio, LCR, NSFR, ROA, NPL_ratio]
        Traditional ratios move slowly (quarterly reporting in reality);
        we simulate them at daily granularity but with strong
        autocorrelation and only a soft, delayed response to risk
        (capital erosion lags market stress by design).

        Driven by `node_risk` (systemic + idiosyncratic combined, already
        fragility-weighted) rather than the raw shared stress factor, so
        each institution's capital erosion trajectory reflects its own
        risk profile, not a uniformly-rescaled copy of everyone else's.
        """
        f = self.feat_dims.traditional
        out = np.zeros((n, t, f))
        base = np.array([0.13, 0.06, 1.20, 1.10, 0.011, 0.015])  # realistic starting levels
        vol = np.array([0.004, 0.002, 0.05, 0.03, 0.001, 0.003])
        for i in range(n):
            level = base.copy()
            for ti in range(t):
                # slow erosion under sustained node-level risk
                drag = node_risk[i, ti] * 0.0015
                level = level + self.rng.normal(0, vol) - np.array([drag, drag * 0.5, drag * 2, drag * 1.5, drag, -drag * 3])
                level = np.clip(level, [0.04, 0.02, 0.5, 0.5, -0.02, 0.0], [0.25, 0.15, 2.5, 2.0, 0.03, 0.15])
                out[i, ti] = level
        return out

    def _simulate_market(self, n, t, node_risk, lag) -> np.ndarray:
        """
        Columns: [CDS_spread_bps, equity_implied_vol, credit_spread_bps,
                   daily_stock_return, bid_ask_spread_bps]
        Market variables react FAST and with amplification to risk,
        which is why they carry most of the short-horizon predictive
        signal for a 7-10 day-ahead model. Driven by `node_risk`
        (systemic + idiosyncratic) rather than raw shared stress, for
        the same node-differentiation reason as the traditional layer.
        """
        f = self.feat_dims.market
        out = np.zeros((n, t, f))
        for i in range(n):
            lagged_risk = np.roll(node_risk[i], lag[i])
            lagged_risk[: lag[i]] = 0
            lagged_risk = np.clip(lagged_risk, 0, None)
            cds = 60 + 220 * lagged_risk + self.rng.normal(0, 8, t)
            vol = 15 + 25 * lagged_risk + self.rng.normal(0, 2, t)
            credit_spread = 80 + 150 * lagged_risk + self.rng.normal(0, 10, t)
            ret = -0.01 * lagged_risk + self.rng.normal(0, 0.012, t)
            bid_ask = 2 + 6 * lagged_risk + self.rng.normal(0, 0.5, t)
            out[i, :, 0] = np.clip(cds, 10, None)
            out[i, :, 1] = np.clip(vol, 5, None)
            out[i, :, 2] = np.clip(credit_spread, 20, None)
            out[i, :, 3] = ret
            out[i, :, 4] = np.clip(bid_ask, 0.5, None)
        return out

    def _simulate_macro(self, t, stress) -> np.ndarray:
        """
        Columns: [VIX, yield_curve_10y2y, TED_spread, credit_to_gdp_gap]
        These are system-wide (identical across nodes at a given time)
        but each node's exposure to them is later learned implicitly by
        the GAT via attention, and explicitly by concatenation into the
        node feature vector.
        """
        f = self.feat_dims.macro
        out = np.zeros((t, f))
        vix = 15 + 20 * np.clip(stress, 0, None) + self.rng.normal(0, 1.5, t)
        yc = 1.0 - 1.5 * np.clip(stress, 0, None) + self.rng.normal(0, 0.1, t)  # curve flattens/inverts under stress
        ted = 0.3 + 0.8 * np.clip(stress, 0, None) + self.rng.normal(0, 0.05, t)
        credit_gap = 2.0 + 4.0 * np.clip(stress, 0, None) + self.rng.normal(0, 0.3, t)
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = vix, yc, ted, credit_gap
        return out

    def _simulate_labels(self, n, t, node_risk) -> np.ndarray:
        """
        A node is labeled distressed at time `ti` if its *forward*
        risk driver (node_risk at ti + horizon_days) crosses a
        threshold. This bakes the prediction target directly into
        "will this bank be in trouble H days from now", matching the
        stated business goal.

        The threshold is calibrated ONLY on the first
        `distress_calibration_days` of node_risk (a "regulator
        calibrates the trigger level once, from historical experience,
        then applies it going forward" burn-in period) and then held
        FIXED across the entire series. This is important for two
        reasons: (1) it avoids a lookahead bug where a whole-series
        quantile threshold implicitly uses information from days that,
        from an earlier point in time, hadn't happened yet, and (2) a
        fixed threshold does not adapt to "the back half of the series
        happened to be calm", which is what silently zeroed out the
        positive class in val/test under the old whole-series-quantile
        design. Because `node_risk` is now genuinely node-differentiated
        (systemic + idiosyncratic, see `_simulate_idiosyncratic_factors`),
        each institution also gets its OWN distinct set of distress days
        rather than a rescaled copy of every other node's.
        """
        h = self.cfg.horizon_days
        calib = min(self.cfg.distress_calibration_days, t // 2)
        labels = np.zeros((n, t), dtype=np.int64)
        for i in range(n):
            threshold = np.quantile(node_risk[i, :calib], self.cfg.distress_quantile)
            future = np.zeros(t)
            future[: t - h] = node_risk[i, h:]
            labels[i] = (future > threshold).astype(np.int64)
        return labels


# --------------------------------------------------------------------------- #
# Convenience loader
# --------------------------------------------------------------------------- #
def load_panel(cfg: DataConfig, feat_dims: FeatureDims, use_cache: bool = True) -> RawPanel:
    """
    Loads a cached panel from `cfg.data_dir` if present, otherwise
    generates one with `SyntheticMarketDataProvider` and caches it.
    Swap this function's body to call a real `MarketDataProvider`
    implementation once vendor credentials are available.
    """
    os.makedirs(cfg.data_dir, exist_ok=True)
    cache_path = os.path.join(cfg.data_dir, "synthetic_panel.npz")

    if use_cache and os.path.exists(cache_path):
        npz = np.load(cache_path, allow_pickle=True)
        # `.files` lets us detect an OLD cache written before
        # traditional_columns/market_columns existed, so upgrading
        # this code doesn't force everyone to blow away and
        # regenerate their cached synthetic panel.
        trad_cols = [str(c) for c in npz["traditional_columns"]] if "traditional_columns" in npz.files else []
        mkt_cols = [str(c) for c in npz["market_columns"]] if "market_columns" in npz.files else []
        return RawPanel(
            tickers=list(npz["tickers"]),
            dates=pd.to_datetime(npz["dates"]),
            traditional=npz["traditional"],
            market=npz["market"],
            macro=npz["macro"],
            labels=npz["labels"],
            traditional_columns=trad_cols,
            market_columns=mkt_cols,
        )

    provider = SyntheticMarketDataProvider(cfg, feat_dims)
    panel = provider.load()

    np.savez(
        cache_path,
        tickers=np.array(panel.tickers),
        dates=panel.dates.values,
        traditional=panel.traditional,
        market=panel.market,
        macro=panel.macro,
        labels=panel.labels,
        traditional_columns=np.array(panel.traditional_columns),
        market_columns=np.array(panel.market_columns),
    )
    return panel


def chronological_split(
    panel: RawPanel, val_fraction: float, test_fraction: float
) -> Tuple[slice, slice, slice]:
    """
    Time-series-safe split: train/val/test are contiguous, chronological
    blocks (never shuffled) so the model is never trained on data that
    is chronologically "after" what it's validated/tested on -- a
    common leakage bug in naive financial ML pipelines.
    """
    t = panel.traditional.shape[1]
    test_start = int(t * (1 - test_fraction))
    val_start = int(test_start * (1 - val_fraction))
    return slice(0, val_start), slice(val_start, test_start), slice(test_start, t)


if __name__ == "__main__":
    from config import CONFIG

    panel = load_panel(CONFIG.data, CONFIG.feature_dims, use_cache=False)
    print(f"Loaded panel: {len(panel.tickers)} institutions x {panel.traditional.shape[1]} days")
    print(f"Distress rate: {panel.labels.mean():.3%}")
