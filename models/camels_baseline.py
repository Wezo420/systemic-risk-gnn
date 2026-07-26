"""
models/camels_baseline.py
===========================
A genuine CAMELS-style regulatory-trigger baseline, plus a lead-time
comparison utility against the GAT+GRU model. This is the piece that
was completely MISSING from the original repo: the README and (by
extension) any resume bullet claiming "a 7 to 10 day early warning
advantage over traditional CAMELS-based regulatory triggers" had
nothing to actually compute that advantage against -- there was no
CAMELS implementation anywhere in the codebase. This module builds
one, deliberately kept simple and traditional (linear, transparent,
supervisor-legible), so the comparison is fair: the GNN's advantage
should come from its architecture (graph contagion + temporal memory +
alt-data), not from a straw-man baseline.

What CAMELS actually is, and what this baseline can/can't replicate
------------------------------------------------------------------------
CAMELS is a supervisory rating framework (Capital adequacy, Asset
quality, Management, Earnings, Liquidity, Sensitivity to market risk)
used by US bank examiners. In practice, examiners assign each
component a 1-5 score using BOTH quantitative ratios AND qualitative,
on-site supervisory judgment (management quality, risk-culture
assessment) that isn't observable from public data at all. This
baseline honestly only replicates the QUANTITATIVE half -- Capital,
Asset quality, Earnings, and Liquidity, each backed by a real ratio
already present in the traditional layer -- via a simple weighted
composite z-score against a fixed, pre-calibrated threshold, which is
a fair characterization of how a quantitative "early-warning trigger"
built on CAMELS-style ratios actually works in practice (this is
exactly the design of real regulatory early-warning systems like the
FDIC's statistical CAMELS off-site monitoring surveillance ranking).
It explicitly does NOT attempt to simulate Management or Sensitivity-
to-market-risk scores, since those require examiner judgment this
pipeline has no access to -- see `CAMELS_COMPONENT_MAP` below, which
documents this gap inline rather than silently faking two components.

Design choices, and why they mirror the rest of this codebase
------------------------------------------------------------------
  * TRADITIONAL-LAYER-ONLY inputs: no market data, no macro, no NLP,
    and NO graph structure -- a real CAMELS trigger is computed
    per-institution from accounting ratios alone. Feeding it the same
    four-pillar feature pyramid as the GNN would make it a different,
    stronger baseline than what "CAMELS-based regulatory triggers"
    actually means, and would understate the GNN's genuine advantage
    (contagion visibility, faster-moving market/NLP signals) with an
    apples-to-oranges comparison.
  * SAME anti-lookahead threshold calibration as
    `data_loader.SyntheticMarketDataProvider._simulate_labels` and
    `config.CausalConfig`: the composite score's flagging threshold is
    calibrated ONLY on an initial burn-in window and then held fixed,
    mirroring "a regulator calibrates the trigger level once, from
    historical experience, then applies it going forward" -- exactly
    the same anti-leakage discipline already used elsewhere in this
    project, so the baseline isn't accidentally given an unfair
    advantage (or disadvantage) via a threshold that secretly knows
    the future.
  * Column lookup by NAME (via `RawPanel.traditional_columns`, added
    in this pass -- see data/data_loader.py's RawPanel docstring),
    not by hardcoded index, so this baseline works correctly whether
    it's pointed at the synthetic schema OR the real FDIC-derived
    schema in real_data_loader.py, without silently mismatching
    columns the way `feature_pyramid.py` did before that fix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from data.data_loader import RawPanel

# --------------------------------------------------------------------------- #
# CAMELS component -> traditional-layer column mapping
# --------------------------------------------------------------------------- #
# Each entry: component letter -> list of (column_name_synthetic,
# column_name_real, sign). `sign` = +1 means HIGHER values indicate
# MORE risk (e.g. NPL ratio, rapid asset growth); -1 means HIGHER
# values indicate LESS risk (e.g. capital ratios, liquidity ratios).
# Two column-name variants are listed per component because the
# synthetic and real-data schemas use different confirmed field names
# (see real_data_loader.py's module docstring for why) -- the baseline
# looks up whichever one is actually present in the panel it's given.
CAMELS_COMPONENT_MAP: Dict[str, List[Tuple[str, str, int]]] = {
    "C": [  # Capital adequacy
        ("cet1_ratio", "equity_to_assets", -1),
        ("leverage_ratio", "equity_to_assets", -1),
    ],
    "A": [  # Asset quality
        ("npl_ratio", "qoq_asset_growth", +1),  # real-data proxy: rapid growth precedes asset-quality problems
                                                  # (documented in real_data_loader.py -- e.g. SVB's growth spike)
    ],
    "E": [  # Earnings
        ("roa", "roa", -1),
    ],
    "L": [  # Liquidity
        ("lcr", "deposit_to_assets", -1),
        ("nsfr", "deposit_to_assets", -1),
    ],
    # "M" (Management) and "S" (Sensitivity to market risk) are
    # deliberately absent: both require supervisory/examiner judgment
    # not present in public accounting data. A production system that
    # wanted true M/S coverage would need actual examination ratings
    # (confidential, not publicly available) or a qualitative proxy
    # (e.g. Groq's `management_tone_score` from 10-K MD&A language --
    # see data/groq_10k_parser.py) -- but folding that in here would
    # blur the "traditional ratios only" comparison this baseline is
    # meant to be, so it's left out and documented rather than faked.
}


@dataclass
class CamelsConfig:
    calibration_days: int = 500     # SAME convention as DataConfig.distress_calibration_days
    flag_quantile: float = 0.88     # SAME convention as DataConfig.distress_quantile
    horizon_days: int = 10          # forward-looking horizon the flag is meant to warn about


@dataclass
class CamelsResult:
    composite_score: np.ndarray   # [N, T] higher = more distressed
    threshold: np.ndarray          # [N] per-node fixed threshold (calibrated once)
    flags: np.ndarray               # [N, T] binary, 1 = CAMELS-style trigger fired
    components_used: Dict[str, List[str]]  # which columns were actually found, for transparency


class CamelsBaseline:
    """
    Computes a simple, transparent, traditional-ratios-only composite
    distress score per institution per day, calibrated the same
    anti-lookahead way as the rest of this project, to serve as the
    "traditional CAMELS-based regulatory trigger" the GNN is compared
    against.
    """

    def __init__(self, cfg: Optional[CamelsConfig] = None):
        self.cfg = cfg or CamelsConfig()

    def compute(self, panel: RawPanel) -> CamelsResult:
        columns = panel.traditional_columns
        if not columns:
            raise ValueError(
                "panel.traditional_columns is empty -- CamelsBaseline needs to know each traditional-"
                "layer column's name to build the composite score. If you're loading an OLD cached "
                ".npz panel written before this field existed, delete data_cache/synthetic_panel.npz "
                "and regenerate it."
            )

        n, t, _ = panel.traditional.shape
        z = self._zscore_columns(panel.traditional, columns)  # [N, T, F], per-column z-scores

        component_scores = []
        components_used: Dict[str, List[str]] = {}
        for component, candidates in CAMELS_COMPONENT_MAP.items():
            used_this_component = []
            signed_cols = []
            for synth_name, real_name, sign in candidates:
                for name in (synth_name, real_name):
                    if name in columns and name not in used_this_component:
                        idx = columns.index(name)
                        signed_cols.append(sign * z[:, :, idx])
                        used_this_component.append(name)
            if signed_cols:
                component_scores.append(np.mean(signed_cols, axis=0))  # [N, T]
                components_used[component] = used_this_component

        if not component_scores:
            raise ValueError(
                f"None of CAMELS_COMPONENT_MAP's expected column names were found in "
                f"panel.traditional_columns={columns}. Extend CAMELS_COMPONENT_MAP if you're using a "
                f"different traditional-layer schema."
            )

        # Equal-weighted average across whichever components were
        # actually resolvable -- a real supervisory CAMELS composite
        # also equal-weights its five components absent a specific
        # institution-level override, so this is a faithful default.
        composite = np.mean(component_scores, axis=0)  # [N, T], higher = more distressed

        threshold = self._calibrate_threshold(composite)
        flags = (composite > threshold[:, None]).astype(np.int64)

        return CamelsResult(composite_score=composite, threshold=threshold, flags=flags,
                             components_used=components_used)

    # ------------------------------------------------------------------ #
    def _zscore_columns(self, traditional: np.ndarray, columns: List[str]) -> np.ndarray:
        """
        Per-node, per-column z-score using ONLY the calibration window
        for mean/std -- same anti-lookahead discipline as
        FeaturePyramidBuilder.normalize() being fit on the train slice
        only. A CAMELS-style trigger calibrated on a bank's own
        historical range is realistic (that's how quantitative
        surveillance ranking systems are actually built), whereas
        z-scoring against the FULL series (including future data) is
        the same lookahead bug this project already fixed once in
        data_loader.py's label calibration.
        """
        n, t, f = traditional.shape
        calib = min(self.cfg.calibration_days, t // 2)
        mean = traditional[:, :calib, :].mean(axis=1, keepdims=True)   # [N, 1, F]
        std = traditional[:, :calib, :].std(axis=1, keepdims=True)
        std[std < 1e-8] = 1.0
        return (traditional - mean) / std

    def _calibrate_threshold(self, composite: np.ndarray) -> np.ndarray:
        calib = min(self.cfg.calibration_days, composite.shape[1] // 2)
        return np.quantile(composite[:, :calib], self.cfg.flag_quantile, axis=1)


# --------------------------------------------------------------------------- #
# Early-warning-advantage comparison
# --------------------------------------------------------------------------- #
@dataclass
class EarlyWarningComparison:
    ticker: str
    failure_date: str
    gnn_first_flag_day: Optional[str]
    gnn_lead_days: Optional[int]
    camels_first_flag_day: Optional[str]
    camels_lead_days: Optional[int]
    advantage_days: Optional[int]  # gnn_lead_days - camels_lead_days; positive = GNN warned earlier


def compare_lead_time(
    dates,  # pd.DatetimeIndex
    ticker: str,
    failure_date: str,
    gnn_probs: np.ndarray,       # [T_eval] MC-Dropout mean probability, aligned to `eval_dates`
    eval_dates,                   # pd.DatetimeIndex aligned 1:1 with gnn_probs
    camels_flags: np.ndarray,     # [T] binary CAMELS flags for this node, aligned to the FULL `dates`
    gnn_threshold: float = 0.5,
) -> EarlyWarningComparison:
    """
    For ONE institution with a real, known failure date: finds the
    earliest day each model flagged it (GNN: MC-Dropout mean
    probability >= gnn_threshold; CAMELS: composite score crossed its
    calibrated threshold) and reports the lead time in calendar days
    before `failure_date` for each, plus the difference. This is the
    exact quantity "a 7 to 10 day early warning advantage over
    traditional CAMELS-based regulatory triggers" is a claim ABOUT --
    running this against real FDIC failure dates (see svb_case_study.py)
    is what makes that claim checkable rather than asserted.

    Returns whatever the run actually produces, including None fields
    if one or both models never flagged the institution at all -- a
    negative or null result is a real finding, not something to
    silently paper over (same principle already stated in
    svb_case_study.py's docstring).
    """
    import pandas as pd
    fail_ts = pd.Timestamp(failure_date)

    gnn_flag_day = None
    for d, p in zip(eval_dates, gnn_probs):
        if p >= gnn_threshold:
            gnn_flag_day = d
            break

    camels_flag_day = None
    for i, d in enumerate(dates):
        if d in eval_dates and camels_flags[i] == 1:
            camels_flag_day = d
            break

    gnn_lead = int((fail_ts - gnn_flag_day).days) if gnn_flag_day is not None else None
    camels_lead = int((fail_ts - camels_flag_day).days) if camels_flag_day is not None else None
    advantage = (gnn_lead - camels_lead) if (gnn_lead is not None and camels_lead is not None) else None

    return EarlyWarningComparison(
        ticker=ticker, failure_date=failure_date,
        gnn_first_flag_day=str(gnn_flag_day.date()) if gnn_flag_day is not None else None,
        gnn_lead_days=gnn_lead,
        camels_first_flag_day=str(camels_flag_day.date()) if camels_flag_day is not None else None,
        camels_lead_days=camels_lead,
        advantage_days=advantage,
    )


def compare_detection_quality(
    gnn_probs: np.ndarray, camels_scores: np.ndarray, labels: np.ndarray
) -> Dict[str, float]:
    """
    Complements the single-institution lead-time story with a proper
    aggregate quality comparison (AUROC/AUPRC) across every (window,
    institution) prediction pooled together -- the same metric
    train.py's walk-forward mode reports for the GNN, computed here
    for BOTH models on the identical label set so "92% AUC-ROC" (GNN)
    can be reported ALONGSIDE the CAMELS baseline's AUC-ROC on the
    same data, not in isolation. A single bank's lead-time anecdote
    (e.g. the SVB case study) is illustrative; this is the number
    that's actually defensible to report as "an early warning
    advantage" in aggregate.
    """
    has_both_classes = len(np.unique(labels)) > 1
    if not has_both_classes:
        return {"gnn_auroc": float("nan"), "gnn_auprc": float("nan"),
                "camels_auroc": float("nan"), "camels_auprc": float("nan")}
    return {
        "gnn_auroc": roc_auc_score(labels, gnn_probs),
        "gnn_auprc": average_precision_score(labels, gnn_probs),
        "camels_auroc": roc_auc_score(labels, camels_scores),
        "camels_auprc": average_precision_score(labels, camels_scores),
    }


if __name__ == "__main__":
    # Offline smoke test: synthetic panel, no network needed.
    from config import CONFIG
    from data.data_loader import load_panel

    panel = load_panel(CONFIG.data, CONFIG.feature_dims)
    baseline = CamelsBaseline()
    result = baseline.compute(panel)

    print(f"Composite score shape: {result.composite_score.shape}")
    print(f"Components actually used: {result.components_used}")
    print(f"CAMELS flag rate: {result.flags.mean():.3%} (compare against panel.labels.mean()="
          f"{panel.labels.mean():.3%} -- these need not match exactly, but should be the same order "
          f"of magnitude for a sane calibration)")

    quality = compare_detection_quality(
        gnn_probs=np.random.default_rng(0).uniform(0, 1, panel.labels.size),  # placeholder stand-in for a real GNN's output
        camels_scores=result.composite_score.flatten(),
        labels=panel.labels.flatten(),
    )
    print(f"CAMELS-only AUROC on the synthetic panel (sanity check, not the real comparison -- "
          f"that needs a trained GNN's actual probabilities, see svb_case_study.py): "
          f"auroc={quality['camels_auroc']:.3f} auprc={quality['camels_auprc']:.3f}")
    print("\nmodels/camels_baseline.py offline smoke test passed.")
