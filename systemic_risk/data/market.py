"""
systemic_risk/data/market.py
============================
Market pillar: features engineered from each bank's adjusted price and
volume history, plus two system-wide bank-sector features.

Per bank (all strictly backward-looking: value at t uses data up to t)
  ret_1d, ret_5d, ret_20d   log returns (momentum / sell-off pressure)
  vol_20d, vol_60d          annualised realised volatility. Stands in for
                            option-implied volatility and CDS spreads, which
                            are licensed data with no free history.
  parkinson_vol_20d         high-low range volatility (Parkinson, 1980), which is
                            more efficient than close-to-close and catches intraday stress
  drawdown_252d             1 - P_t / 52-week high
  excess_ret_20d            ret_20d minus the equal-weighted bank-index return
                            (idiosyncratic vs systemic weakness)
  amihud_20d                log Amihud (2002) illiquidity, mean |r| / dollar volume
  volume_z_60d              abnormal trading volume (log-volume z-score)
System-wide (identical for every node on a given day)
  bank_index_ret_20d, bank_index_vol_20d   equal-weighted universe of active banks
"""

from __future__ import annotations

import warnings
from typing import List

import numpy as np
import pandas as pd

MARKET_FEATURES: List[str] = [
    "ret_1d", "ret_5d", "ret_20d", "vol_20d", "vol_60d", "parkinson_vol_20d",
    "drawdown_252d", "excess_ret_20d", "amihud_20d", "volume_z_60d",
    "bank_index_ret_20d", "bank_index_vol_20d",
]


def build_market_pillar(adj_close: np.ndarray, adj_high: np.ndarray, adj_low: np.ndarray,
                        dollar_volume: np.ndarray, active: np.ndarray,
                        short: int = 20, long: int = 60, dd_window: int = 252,
                        periods_per_year: int = 252) -> np.ndarray:
    """Inputs are [N, T] arrays (NaN where no trade). Returns [N, T, len(MARKET_FEATURES)]."""
    n, t_len = adj_close.shape
    ann = np.sqrt(periods_per_year)
    logp = np.log(adj_close)
    r1 = np.diff(logp, axis=1, prepend=np.nan)                    # [N, T]

    # Equal-weighted bank index from ACTIVE banks only (point-in-time membership).
    r_active = np.where(active, r1, np.nan)
    with warnings.catch_warnings():                             # days with no active bank -> NaN -> 0
        warnings.simplefilter("ignore", RuntimeWarning)
        idx_ret = np.nanmean(r_active, axis=0)                   # [T]
    idx_ret = np.nan_to_num(idx_ret, nan=0.0)
    idx_s = pd.Series(idx_ret)
    idx_ret_20 = idx_s.rolling(short, min_periods=short // 2).sum().to_numpy()
    idx_vol_20 = (idx_s.rolling(short, min_periods=short // 2).std() * ann).to_numpy()

    out = np.full((n, t_len, len(MARKET_FEATURES)), np.nan)
    for i in range(n):
        r = pd.Series(r1[i])
        lp = pd.Series(logp[i])
        p = pd.Series(adj_close[i])
        hl = pd.Series(np.log(adj_high[i] / adj_low[i]))
        dv = pd.Series(dollar_volume[i]).where(lambda x: x > 0)
        logv = np.log(dv)

        ret_20 = (lp - lp.shift(short)).to_numpy()
        feats = {
            "ret_1d": r.to_numpy(),
            "ret_5d": (lp - lp.shift(5)).to_numpy(),
            "ret_20d": ret_20,
            "vol_20d": (r.rolling(short, min_periods=short // 2).std() * ann).to_numpy(),
            "vol_60d": (r.rolling(long, min_periods=long // 2).std() * ann).to_numpy(),
            # Parkinson estimator: sigma^2 = E[(ln H/L)^2] / (4 ln 2)
            "parkinson_vol_20d": (np.sqrt((hl ** 2).rolling(short, min_periods=short // 2).mean()
                                          / (4 * np.log(2))) * ann).to_numpy(),
            "drawdown_252d": (1.0 - p / p.rolling(dd_window, min_periods=20).max()).to_numpy(),
            "excess_ret_20d": ret_20 - idx_ret_20,
            # x1e9 rescales to "per $1bn traded" so the log is well conditioned.
            "amihud_20d": np.log1p((r.abs() / dv * 1e9).rolling(short, min_periods=short // 2).mean()).to_numpy(),
            "volume_z_60d": ((logv - logv.rolling(long, min_periods=long // 2).mean())
                             / logv.rolling(long, min_periods=long // 2).std()).to_numpy(),
            "bank_index_ret_20d": idx_ret_20,
            "bank_index_vol_20d": idx_vol_20,
        }
        out[i] = np.stack([feats[f] for f in MARKET_FEATURES], axis=-1)
    out[~active] = np.nan                                         # inactive nodes carry no features
    return out
