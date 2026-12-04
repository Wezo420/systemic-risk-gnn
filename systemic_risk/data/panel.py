"""
systemic_risk/data/panel.py
===========================
Assembles the point-in-time, four-pillar bank panel that every model and
baseline consumes.

    capital    [N, T, 13]  FDIC call-report CAMELS ratios (published-date aligned)
    market     [N, T, 12]  Tiingo price/volume features
    macro      [T, 8]      FRED + BIS system-wide indicators (broadcast to nodes later)
    sentiment  [N, T, 4]   FinBERT scores of earnings calls (call-date aligned)

plus the node activity mask (which banks exist on each date), distress
labels with their validity mask, the per-bank return series used to
discover Granger-causal edges, and the distress proxy used to screen
features by Granger causality.

The panel is cached as a single compressed .npz (+ JSON metadata), so
expensive downloads and FinBERT scoring run once per configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from systemic_risk.config import Config
from systemic_risk.data.labels import DistressEvent, build_labels, failure_index
from systemic_risk.data.market import MARKET_FEATURES, build_market_pillar
from systemic_risk.data.sources.fdic import CAPITAL_FEATURES
from systemic_risk.data.sources.macro import MACRO_FEATURES
from systemic_risk.data.sentiment import SENTIMENT_FEATURES

PILLARS = ("capital", "market", "macro", "sentiment")
BARS_PER_DAY = {"1d": 1, "1h": 7}   # regular US session: 09:30-16:00 -> 7 hourly bars


@dataclass
class Panel:
    tickers: List[str]
    dates: pd.DatetimeIndex
    pillars: Dict[str, np.ndarray]            # macro is [T, F]; the others [N, T, F]
    feature_names: Dict[str, List[str]]
    active: np.ndarray                        # [N, T] bool
    labels: np.ndarray                        # [N, T] int8
    label_mask: np.ndarray                    # [N, T] bool
    returns: np.ndarray                       # [N, T] log returns (Granger edges)
    distress_proxy: np.ndarray                # [N, T] trailing drawdown (Granger feature target)
    events: List[DistressEvent] = field(default_factory=list)
    failure_dates: List[Optional[str]] = field(default_factory=list)
    frequency: str = "1d"

    @property
    def n_nodes(self) -> int:
        return len(self.tickers)

    @property
    def n_steps(self) -> int:
        return len(self.dates)

    def date_index(self, date: str) -> int:
        """Index of the first panel date on/after `date`."""
        return int(np.searchsorted(self.dates.values, np.datetime64(pd.Timestamp(date))))

    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"pillar_{k}": v for k, v in self.pillars.items()}
        np.savez_compressed(path, dates=self.dates.values.astype("datetime64[ns]"), active=self.active,
                            labels=self.labels, label_mask=self.label_mask, returns=self.returns,
                            distress_proxy=self.distress_proxy, **arrays)
        meta = {"tickers": self.tickers, "feature_names": self.feature_names, "frequency": self.frequency,
                "failure_dates": self.failure_dates,
                "events": [{"node": int(e.node), "t": int(e.t), "kind": e.kind} for e in self.events]}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "Panel":
        path = Path(path)
        z = np.load(path, allow_pickle=False)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        pillars = {k[len("pillar_"):]: z[k] for k in z.files if k.startswith("pillar_")}
        return cls(tickers=meta["tickers"], dates=pd.DatetimeIndex(z["dates"]), pillars=pillars,
                   feature_names=meta["feature_names"], active=z["active"], labels=z["labels"],
                   label_mask=z["label_mask"], returns=z["returns"], distress_proxy=z["distress_proxy"],
                   events=[DistressEvent(**e) for e in meta["events"]],
                   failure_dates=meta["failure_dates"], frequency=meta.get("frequency", "1d"))


# --------------------------------------------------------------------------- #
def _calendar(price_frames: Dict[str, pd.DataFrame], start: str, end: str, min_banks: int = 5) -> pd.DatetimeIndex:
    """Trading calendar = timestamps on which at least `min_banks` banks traded."""
    counts = pd.concat([pd.Series(1, index=df.index) for df in price_frames.values() if len(df)], axis=1).sum(axis=1)
    cal = counts[counts >= min_banks].index.sort_values()
    return cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end) + pd.Timedelta(days=1))]


def _align(price_frames, tickers, dates, column: str, ffill_limit: int) -> np.ndarray:
    out = np.full((len(tickers), len(dates)), np.nan)
    for i, tk in enumerate(tickers):
        df = price_frames.get(tk)
        if df is None or df.empty or column not in df:
            continue
        s = df[column].reindex(dates)
        last_real = df.index.max()
        # Fill short gaps (trading halts) but never extend past the last real print.
        if ffill_limit > 0:
            s = s.ffill(limit=ffill_limit)
            s[s.index > last_real] = np.nan
        out[i] = s.to_numpy(dtype=float)
    return out


def build_activity_mask(close: np.ndarray, dates, failure_dates, min_history: int) -> np.ndarray:
    """A bank is an active node once it has `min_history` prices, while it trades, and before it fails."""
    has_price = ~np.isnan(close)
    history = np.cumsum(has_price, axis=1)
    active = has_price & (history >= min_history)
    for i, fd in enumerate(failure_dates):
        f_idx = failure_index(dates, fd)
        if f_idx is not None:
            active[i, f_idx:] = False
    return active


def assemble_panel(cfg: Config, banks, price_frames: Dict[str, pd.DataFrame], capital: np.ndarray,
                   macro: np.ndarray, sentiment: np.ndarray, dates: pd.DatetimeIndex) -> Panel:
    """Pure (network-free) assembly step; unit-tested with synthetic inputs."""
    bpd = BARS_PER_DAY[cfg.data.frequency]
    tickers = [b.ticker for b in banks]
    failure_dates = [b.failure_date for b in banks]
    close = _align(price_frames, tickers, dates, "adj_close", ffill_limit=5 * bpd)
    high = _align(price_frames, tickers, dates, "adj_high", ffill_limit=5 * bpd)
    low = _align(price_frames, tickers, dates, "adj_low", ffill_limit=5 * bpd)
    volume = _align(price_frames, tickers, dates, "adj_volume", ffill_limit=0)
    high = np.where(np.isnan(high), close, high)
    low = np.where(np.isnan(low), close, low)

    active = build_activity_mask(close, dates, failure_dates, cfg.data.min_history_days * bpd)
    # adj_close * adj_volume equals raw dollar volume (split adjustments cancel).
    market = build_market_pillar(close, high, low, close * np.nan_to_num(volume),
                                 active, short=cfg.data.short_window * bpd, long=cfg.data.long_window * bpd,
                                 dd_window=cfg.data.drawdown_window * bpd, periods_per_year=252 * bpd)
    labels, label_mask, events = build_labels(close, active, dates, failure_dates,
                                              horizon=cfg.labels.horizon_days * bpd,
                                              crash=cfg.labels.crash_drawdown,
                                              merge_days=cfg.labels.event_merge_days * bpd)
    returns = np.where(active, market[:, :, MARKET_FEATURES.index("ret_1d")], np.nan)
    proxy = np.where(active, market[:, :, MARKET_FEATURES.index("drawdown_252d")], np.nan)
    capital = np.where(active[:, :, None], capital, np.nan)
    sentiment = np.where(active[:, :, None], sentiment, np.nan)
    return Panel(tickers=tickers, dates=dates,
                 pillars={"capital": capital, "market": market, "macro": macro, "sentiment": sentiment},
                 feature_names={"capital": list(CAPITAL_FEATURES), "market": list(MARKET_FEATURES),
                                "macro": list(MACRO_FEATURES), "sentiment": list(SENTIMENT_FEATURES)},
                 active=active, labels=labels, label_mask=label_mask, returns=returns,
                 distress_proxy=proxy, events=events, failure_dates=failure_dates,
                 frequency=cfg.data.frequency)


def build_panel(cfg: Config, banks=None, verbose: bool = True) -> Panel:
    """Downloads (or reads from cache) all four pillars and assembles the panel."""
    from systemic_risk.data.sentiment import align_sentiment, score_transcripts
    from systemic_risk.data.sources.fdic import build_capital_pillar
    from systemic_risk.data.sources.macro import build_macro_pillar
    from systemic_risk.data.sources.tiingo import TiingoClient, fetch_universe_prices
    from systemic_risk.data.sources.transcripts import load_transcripts
    from systemic_risk.data.universe import get_universe

    banks = banks or get_universe()
    d = cfg.data
    # Fetch from 1 January of the previous year, so the 252-day rolling
    # features are defined from the first panel day (and the request range,
    # hence the cache key, is stable).
    fetch_start = f"{pd.Timestamp(d.start_date).year - 1}-01-01"

    print("[market] Tiingo prices ...")
    if d.frequency == "1d":
        prices = fetch_universe_prices(banks, fetch_start, d.end_date, d.cache_dir, verbose=verbose)
    elif d.frequency == "1h":
        client = TiingoClient(d.cache_dir)
        prices = {b.ticker: client.fetch_intraday(b.tiingo_symbol, fetch_start, d.end_date) for b in banks}
    else:
        raise ValueError(f"Unsupported frequency {d.frequency!r}; use '1d' or '1h'.")
    dates_full = _calendar(prices, fetch_start, d.end_date)

    print("[capital] FDIC call reports ...")
    capital, _ = build_capital_pillar(banks, dates_full, d.cache_dir, d.call_report_lag_days, verbose=verbose)

    print("[macro] FRED + BIS ...")
    macro = build_macro_pillar(dates_full, d.cache_dir, d.daily_macro_lag_days, d.weekly_macro_lag_days,
                               d.bis_credit_gap_lag_days)

    print("[sentiment] earnings-call transcripts + FinBERT ...")
    transcripts = load_transcripts([b.transcript_symbol for b in banks], d.cache_dir)
    print(f"    {len(transcripts)} calls for {transcripts['symbol'].nunique()} banks")
    scores = score_transcripts(transcripts, d.cache_dir, device=cfg.train.device, verbose=verbose)
    sentiment = np.stack([align_sentiment(scores, b.transcript_symbol, dates_full, d.transcript_lag_days)
                          for b in banks])

    panel = assemble_panel(cfg, banks, prices, capital, macro, sentiment, dates_full)
    return trim_panel(panel, d.start_date, d.end_date)


def trim_panel(panel: Panel, start: str, end: str) -> Panel:
    """Restrict the panel to [start, end] AFTER features were computed on the longer history."""
    keep = (panel.dates >= pd.Timestamp(start)) & (panel.dates <= pd.Timestamp(end) + pd.Timedelta(days=1))
    idx = np.where(keep)[0]
    lo, hi = idx[0], idx[-1] + 1
    sl = slice(lo, hi)
    pillars = {k: (v[sl] if k == "macro" else v[:, sl]) for k, v in panel.pillars.items()}
    events = [DistressEvent(int(e.node), int(e.t - lo), e.kind) for e in panel.events if lo <= e.t < hi]
    return Panel(tickers=panel.tickers, dates=panel.dates[sl], pillars=pillars, feature_names=panel.feature_names,
                 active=panel.active[:, sl], labels=panel.labels[:, sl], label_mask=panel.label_mask[:, sl],
                 returns=panel.returns[:, sl], distress_proxy=panel.distress_proxy[:, sl], events=events,
                 failure_dates=panel.failure_dates, frequency=panel.frequency)


def panel_cache_path(cfg: Config) -> Path:
    d = cfg.data
    return Path(d.cache_dir) / f"panel_{d.frequency}_{d.start_date}_{d.end_date}.npz"


def load_or_build_panel(cfg: Config, rebuild: bool = False, verbose: bool = True) -> Panel:
    path = panel_cache_path(cfg)
    if path.exists() and not rebuild:
        return Panel.load(str(path))
    panel = build_panel(cfg, verbose=verbose)
    panel.save(str(path))
    return panel
