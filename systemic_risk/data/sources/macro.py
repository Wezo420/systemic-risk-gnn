"""
systemic_risk/data/sources/macro.py
===================================
Macro pillar source: system-wide stress and financial-conditions
indicators from FRED and the BIS (both free, no API key).

Series and rationale
--------------------
  vix               VIXCLS        equity-market fear gauge
  term_spread_10y2y T10Y2Y        curve inversion precedes credit tightening
  term_spread_10y3m T10Y3M        bank NIM / funding-cost pressure (key in 2022-23)
  baa_spread        BAA10Y        corporate credit risk premium. Replaces the ICE BofA
                                  high-yield OAS (BAMLH0A0HYM2), which FRED truncated to
                                  start in Dec 2023 after a licensing change, and the TED
                                  spread (TEDRATE), discontinued with LIBOR in 2022.
  fed_funds_chg_60d DFF           pace of monetary tightening (rate-shock channel, cf. SVB)
  nfci              NFCI          Chicago Fed National Financial Conditions Index (weekly)
  stlfsi            STLFSI4       St. Louis Fed Financial Stress Index (weekly)
  credit_to_gdp_gap BIS WS_CREDIT_GAP, US private non-financial sector, actual minus
                                  one-sided HP trend (Basel III countercyclical buffer guide;
                                  Drehmann & Juselius, 2014, Int. J. Forecasting)

Point-in-time alignment
-----------------------
Each series is shifted by its release lag before being forward-filled
onto the trading calendar (daily: 1 day, weekly: 7 days, BIS quarterly:
120 days), so a value is only used after it could actually have been
observed. FRED's CSV gateway serves the latest data vintage; daily market
series are not revised, while NFCI/STLFSI revisions are small and are a
documented limitation.
"""

from __future__ import annotations

import io
import zipfile
from typing import Dict, Optional

import numpy as np
import pandas as pd

from systemic_risk.data.cache import DiskCache

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BIS_CREDIT_GAP_URL = "https://data.bis.org/static/bulk/WS_CREDIT_GAP_csv_flat.zip"

# feature name -> (FRED series id, release frequency)
FRED_SERIES: Dict[str, tuple] = {
    "vix": ("VIXCLS", "daily"),
    "term_spread_10y2y": ("T10Y2Y", "daily"),
    "term_spread_10y3m": ("T10Y3M", "daily"),
    "baa_spread": ("BAA10Y", "daily"),
    "fed_funds": ("DFF", "daily"),
    "nfci": ("NFCI", "weekly"),
    "stlfsi": ("STLFSI4", "weekly"),
}

MACRO_FEATURES = ["vix", "term_spread_10y2y", "term_spread_10y3m", "baa_spread",
                  "fed_funds_chg_60d", "nfci", "stlfsi", "credit_to_gdp_gap"]


class MacroClient:
    def __init__(self, cache_dir: str, session=None):
        import requests

        self.session = session or requests.Session()
        self.cache = DiskCache(f"{cache_dir}/http_cache")

    def fred_series(self, series_id: str) -> pd.Series:
        def _fetch():
            resp = self.session.get(FRED_CSV_URL, params={"id": series_id}, timeout=60)
            resp.raise_for_status()
            return resp.text

        text = self.cache.get_or_fetch("fred", series_id, _fetch, ttl_seconds=30 * 86400)
        df = pd.read_csv(io.StringIO(text))
        s = pd.to_numeric(df.iloc[:, 1], errors="coerce")   # "." marks missing days
        s.index = pd.to_datetime(df.iloc[:, 0])
        return s.dropna().sort_index()

    def bis_credit_gap(self, country: str = "US") -> pd.Series:
        """Quarterly credit-to-GDP gap, indexed by quarter-end date."""
        def _fetch():
            resp = self.session.get(BIS_CREDIT_GAP_URL, timeout=120)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                df = pd.read_csv(zf.open(zf.namelist()[0]), low_memory=False)
            # BIS "flat" CSV headers look like "CODE:Label" and values like
            # "US: United States"; match on the code prefix of both.
            col = {c.split(":")[0]: c for c in df.columns}
            mask = (df[col["BORROWERS_CTY"]].astype(str).str.startswith(f"{country}:")
                    & df[col["CG_DTYPE"]].astype(str).str.startswith("C:"))        # C = gap (actual - trend)
            sub = df.loc[mask, [col["TIME_PERIOD"], col["OBS_VALUE"]]]
            return {str(k): float(v) for k, v in zip(sub.iloc[:, 0], sub.iloc[:, 1]) if pd.notna(v)}

        raw = self.cache.get_or_fetch("bis", f"credit_gap|{country}", _fetch, ttl_seconds=30 * 86400)
        if not raw:
            return pd.Series(dtype=float)
        idx = pd.PeriodIndex(list(raw.keys()), freq="Q").to_timestamp(how="end").normalize()
        return pd.Series(list(raw.values()), index=idx).sort_index()


def _lag_and_align(series: pd.Series, dates: pd.DatetimeIndex, lag_days: int) -> np.ndarray:
    """Shift observation dates forward by the release lag, then as-of join onto `dates`."""
    if series.empty:
        return np.full(len(dates), np.nan)
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag_days)
    shifted = shifted[~shifted.index.duplicated(keep="last")]
    return shifted.reindex(shifted.index.union(dates)).ffill().reindex(dates).to_numpy(dtype=float)


def build_macro_pillar(dates: pd.DatetimeIndex, cache_dir: str, daily_lag: int, weekly_lag: int,
                       bis_lag: int, client: Optional[MacroClient] = None) -> np.ndarray:
    """System-wide macro features [T, F_macro] (later broadcast to every bank node)."""
    client = client or MacroClient(cache_dir)
    cols = {}
    for name, (sid, freq) in FRED_SERIES.items():
        lag = daily_lag if freq == "daily" else weekly_lag
        cols[name] = _lag_and_align(client.fred_series(sid), dates, lag)
    # Change in the policy rate over ~a quarter (60 trading days).
    ff = pd.Series(cols.pop("fed_funds"), index=dates)
    cols["fed_funds_chg_60d"] = (ff - ff.shift(60)).to_numpy()
    cols["credit_to_gdp_gap"] = _lag_and_align(client.bis_credit_gap(), dates, bis_lag)
    return np.stack([cols[f] for f in MACRO_FEATURES], axis=-1)
