"""
systemic_risk/data/sources/tiingo.py
====================================
Market pillar source: split/dividend-adjusted equity prices from Tiingo.

Why Tiingo
----------
The early-warning benchmark must include banks that FAILED (otherwise
the evaluation suffers survivorship bias and the SVB case study has no
price data at all). As of Dec 2026, stooq blocks scripted downloads and
Yahoo Finance drops delisted symbols, whereas Tiingo's free tier keeps
full end-of-day history for delisted names (under their post-delisting
symbols, e.g. SIVBQ for SVB Financial). Requires a free API key in the
``TIINGO_API_KEY`` environment variable (see README "Setup").

Two granularities are supported:
* ``fetch_daily``    - end-of-day bars (used by every reported backtest);
* ``fetch_intraday`` - hourly IEX bars for the configurable intraday
  snapshot mode. Free intraday history is short and does not exist for
  delisted symbols, so intraday mode is for monitoring live/recent data.

Every response is cached on disk (``data_cache/http_cache/tiingo_*``);
historical bars for a closed date range never change, so each symbol is
downloaded once. The API key is sent only in the Authorization header and
never written to the cache, logs or exceptions.
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd

from systemic_risk.config import require_env
from systemic_risk.data.cache import DiskCache

TIINGO_DAILY_URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"
TIINGO_IEX_URL = "https://api.tiingo.com/iex/{symbol}/prices"

_KEY_HELP = "Get a free key at https://www.tiingo.com/account/api/token."

# Only the fields the pipeline uses are cached, keeping the cache small.
_DAILY_FIELDS = ["date", "close", "adjClose", "adjHigh", "adjLow", "adjVolume"]


class TiingoClient:
    """Thin, cached, rate-limit-aware Tiingo REST client."""

    def __init__(self, cache_dir: str, session=None, min_interval_s: float = 1.0, max_retries: int = 5):
        import requests  # local import keeps `import systemic_risk` light

        self.session = session or requests.Session()
        self.cache = DiskCache(f"{cache_dir}/http_cache")
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_call = 0.0

    # ------------------------------------------------------------------ #
    def _get_json(self, url: str, params: dict):
        """GET with polite throttling and exponential back-off on 429/5xx."""
        api_key = require_env("TIINGO_API_KEY", _KEY_HELP)
        headers = {"Content-Type": "application/json", "Authorization": f"Token {api_key}"}
        for attempt in range(self.max_retries):
            wait = self.min_interval_s - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            resp = self.session.get(url, params=params, headers=headers, timeout=60)
            if resp.status_code == 404:
                return []                      # unknown symbol / no data for the range
            if resp.status_code in (429, 500, 502, 503, 504):
                # Free tier is limited per hour; back off progressively.
                time.sleep(min(60 * (attempt + 1), 600))
                continue
            if resp.status_code != 200:
                # Deliberately do not include headers (they contain the key).
                raise RuntimeError(f"Tiingo request failed: HTTP {resp.status_code} for {url}")
            return resp.json()
        raise RuntimeError(f"Tiingo request kept failing after {self.max_retries} retries: {url}")

    # ------------------------------------------------------------------ #
    def fetch_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Adjusted daily bars indexed by (tz-naive) trading date.

        Columns: close (raw), adj_close, adj_high, adj_low, adj_volume.
        Returns an empty frame when Tiingo has no data for the symbol/range.
        """
        key = f"daily|{symbol.upper()}|{start}|{end}"

        def _fetch():
            rows = self._get_json(TIINGO_DAILY_URL.format(symbol=symbol.lower()),
                                  {"startDate": start, "endDate": end, "format": "json"})
            return [{k: r.get(k) for k in _DAILY_FIELDS} for r in rows]

        rows = self.cache.get_or_fetch("tiingo_daily", key, _fetch)
        return _rows_to_frame(rows, rename={"adjClose": "adj_close", "adjHigh": "adj_high",
                                            "adjLow": "adj_low", "adjVolume": "adj_volume"})

    def fetch_intraday(self, symbol: str, start: str, end: str, resample: str = "1hour") -> pd.DataFrame:
        """IEX intraday bars (default hourly), indexed by tz-naive US/Eastern timestamps."""
        key = f"iex|{symbol.upper()}|{start}|{end}|{resample}"

        def _fetch():
            rows = self._get_json(TIINGO_IEX_URL.format(symbol=symbol.lower()),
                                  {"startDate": start, "endDate": end, "resampleFreq": resample,
                                   "columns": "open,high,low,close,volume", "format": "json"})
            return [{k: r.get(k) for k in ("date", "close", "high", "low", "volume")} for r in rows]

        rows = self.cache.get_or_fetch("tiingo_iex", key, _fetch)
        df = _rows_to_frame(rows, rename={"close": "adj_close", "high": "adj_high",
                                          "low": "adj_low", "volume": "adj_volume"}, keep_time=True)
        return df


def _rows_to_frame(rows, rename: dict, keep_time: bool = False) -> pd.DataFrame:
    cols = ["close", "adj_close", "adj_high", "adj_low", "adj_volume"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"))
    df = pd.DataFrame(rows).rename(columns=rename)
    ts = pd.to_datetime(df.pop("date"), utc=True)
    if keep_time:
        ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    else:
        ts = ts.dt.tz_localize(None).dt.normalize()
    df.index = pd.DatetimeIndex(ts, name="date")
    if "close" not in df:
        df["close"] = df["adj_close"]
    df = df[[c for c in cols if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_universe_prices(banks, start: str, end: str, cache_dir: str,
                          client: Optional[TiingoClient] = None, verbose: bool = True) -> dict:
    """Daily bars for every bank, keyed by display ticker."""
    client = client or TiingoClient(cache_dir)
    out = {}
    for i, bank in enumerate(banks):
        df = client.fetch_daily(bank.tiingo_symbol, start, end)
        if verbose:
            span = f"{df.index.min().date()}..{df.index.max().date()}" if len(df) else "NO DATA"
            print(f"  [{i + 1:>2}/{len(banks)}] {bank.ticker:<5} ({bank.tiingo_symbol:<6}) {len(df):>5} bars  {span}")
        out[bank.ticker] = df
    return out
