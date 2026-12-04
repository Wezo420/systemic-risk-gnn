"""
systemic_risk/data/sources/fdic.py
==================================
Capital-ratio pillar source: FDIC call reports (free, no API key), plus
the FDIC failed-bank list used for failure labels.

What is extracted and why
-------------------------
The FDIC BankFind ``/financials`` endpoint exposes the quarterly
Consolidated Reports of Condition and Income ("call reports") that US
supervisors use for off-site CAMELS surveillance. We compute one or more
standard ratios for every CAMELS component:

  C  Capital adequacy   tier1_leverage (RBC1AAJ), total_capital_ratio (RBCRWAJ)
  A  Asset quality      noncurrent_loans (NCLNLSR), net_chargeoffs (NTLNLSR)
  M  Management         efficiency_ratio (EEFFR) -- a common quantitative proxy;
                        true "M" ratings need examiner judgement
  E  Earnings           roa (ROA), nim (NIMY)
  L  Liquidity          uninsured_deposit_share (DEPUNA/DEP), cash_to_assets (CHBAL/ASSET),
                        loans_to_deposits (LNLSDEPR), brokered_deposit_share (BRO/DEP)
  S  Sensitivity to     unrealized_securities_loss_to_equity:
     market risk        ((SCHA - SCHF) + (SCAA - SCAF)) / EQ, i.e. held-to-maturity and
                        available-for-sale securities at amortised cost minus fair value,
                        relative to equity -- the exposure that sank SVB
  +  Growth             asset_growth_yoy (rapid balance-sheet growth is a classic
                        pre-failure signal; see Cole & White, 2012, J. Financial Services Research)

Point-in-time alignment
-----------------------
A call report dated at quarter end (REPDTE) is filed ~30-35 days later
and only then becomes public. ``align_point_in_time`` therefore makes each
quarter's values usable only from REPDTE + ``lag_days`` onward (default
45). The previous version of this project forward-filled from REPDTE
itself, which leaked five-plus weeks of future information into every
capital feature.
"""

from __future__ import annotations

import io
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from systemic_risk.data.cache import DiskCache

FDIC_API_BASE = "https://api.fdic.gov/banks"
FDIC_FAILURES_CSV_URL = "https://www.fdic.gov/bank-failures/download-data.csv"

# Raw call-report fields requested from the API.
RAW_FIELDS = ["CERT", "REPDTE", "ASSET", "DEP", "EQ", "ROA", "NIMY", "EEFFR", "RBC1AAJ", "RBCRWAJ",
              "NCLNLSR", "NTLNLSR", "LNLSDEPR", "DEPUNA", "BRO", "CHBAL", "SCHA", "SCHF", "SCAA", "SCAF"]

# Derived feature columns (order defines the capital pillar's column order).
CAPITAL_FEATURES: List[str] = [
    "tier1_leverage", "total_capital_ratio",            # C
    "noncurrent_loans", "net_chargeoffs",               # A
    "efficiency_ratio",                                 # M (proxy)
    "roa", "nim",                                       # E
    "uninsured_deposit_share", "cash_to_assets",        # L
    "loans_to_deposits", "brokered_deposit_share",      # L
    "unrealized_securities_loss_to_equity",             # S
    "asset_growth_yoy",                                 # growth
]

# CAMELS component -> (feature, sign). sign=+1: higher value = MORE risk.
CAMELS_COMPONENTS: Dict[str, List[tuple]] = {
    "C": [("tier1_leverage", -1), ("total_capital_ratio", -1)],
    "A": [("noncurrent_loans", +1), ("net_chargeoffs", +1)],
    "M": [("efficiency_ratio", +1)],
    "E": [("roa", -1), ("nim", -1)],
    "L": [("uninsured_deposit_share", +1), ("cash_to_assets", -1),
          ("loans_to_deposits", +1), ("brokered_deposit_share", +1)],
    "S": [("unrealized_securities_loss_to_equity", +1)],
}


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def compute_camels_ratios(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw call-report rows (one per quarter) -> CAMELS feature frame indexed by REPDTE."""
    if raw.empty:
        return pd.DataFrame(columns=CAPITAL_FEATURES, index=pd.DatetimeIndex([], name="repdte"))
    df = raw.copy()
    for col in RAW_FIELDS:
        if col != "REPDTE":
            df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df["REPDTE"] = pd.to_datetime(df["REPDTE"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["REPDTE"]).sort_values("REPDTE").drop_duplicates("REPDTE", keep="last")

    out = pd.DataFrame(index=pd.DatetimeIndex(df["REPDTE"], name="repdte"))
    v = df.set_index("REPDTE")
    out["tier1_leverage"] = v["RBC1AAJ"]
    out["total_capital_ratio"] = v["RBCRWAJ"]
    out["noncurrent_loans"] = v["NCLNLSR"]
    out["net_chargeoffs"] = v["NTLNLSR"]
    out["efficiency_ratio"] = v["EEFFR"]
    out["roa"] = v["ROA"]
    out["nim"] = v["NIMY"]
    out["uninsured_deposit_share"] = _safe_div(v["DEPUNA"], v["DEP"])
    out["cash_to_assets"] = _safe_div(v["CHBAL"], v["ASSET"])
    out["loans_to_deposits"] = v["LNLSDEPR"]
    out["brokered_deposit_share"] = _safe_div(v["BRO"], v["DEP"])
    # Unrealised losses are reported as cost minus fair value; missing
    # sub-components are treated as zero exposure, not as missing data.
    htm_loss = v["SCHA"].fillna(0) - v["SCHF"].fillna(0)
    afs_loss = v["SCAA"].fillna(0) - v["SCAF"].fillna(0)
    out["unrealized_securities_loss_to_equity"] = _safe_div(htm_loss + afs_loss, v["EQ"])
    out["asset_growth_yoy"] = v["ASSET"] / v["ASSET"].shift(4) - 1.0
    # Efficiency ratios explode when revenue is ~0; winsorise to a sane range.
    out["efficiency_ratio"] = out["efficiency_ratio"].clip(lower=0, upper=300)
    return out[CAPITAL_FEATURES].replace([np.inf, -np.inf], np.nan)


def align_point_in_time(quarterly: pd.DataFrame, dates: pd.DatetimeIndex, lag_days: int) -> pd.DataFrame:
    """Value at date d = latest quarter whose (REPDTE + lag_days) <= d. NaN before the first one."""
    if quarterly.empty:
        return pd.DataFrame(np.nan, index=dates, columns=CAPITAL_FEATURES)
    q = quarterly.copy()
    q.index = q.index + pd.Timedelta(days=lag_days)      # publication date
    q = q[~q.index.duplicated(keep="last")].sort_index()
    left = pd.DataFrame({"date": dates})
    right = q.reset_index()
    right = right.rename(columns={right.columns[0]: "pub_date"})  # index column = publication date
    merged = pd.merge_asof(left.sort_values("date"), right.sort_values("pub_date"),
                           left_on="date", right_on="pub_date", direction="backward")
    merged.index = pd.DatetimeIndex(merged["date"])
    return merged[CAPITAL_FEATURES].reindex(dates)


class FDICClient:
    """Cached client for FDIC BankFind call reports and the failed-bank list."""

    def __init__(self, cache_dir: str, session=None):
        import requests

        self.session = session or requests.Session()
        self.cache = DiskCache(f"{cache_dir}/http_cache")

    def fetch_call_reports(self, cert: int, start: str = "20030101", end: str = "20251231") -> pd.DataFrame:
        key = f"financials|{cert}|{start}|{end}|{','.join(RAW_FIELDS)}"

        def _fetch():
            resp = self.session.get(
                f"{FDIC_API_BASE}/financials",
                params={"filters": f"CERT:{cert} AND REPDTE:[{start} TO {end}]",
                        "fields": ",".join(RAW_FIELDS), "sort_by": "REPDTE", "sort_order": "ASC",
                        "limit": 10000, "format": "json"},
                timeout=60,
            )
            resp.raise_for_status()
            return [row["data"] for row in resp.json().get("data", [])]

        rows = self.cache.get_or_fetch("fdic_financials", key, _fetch)
        return pd.DataFrame(rows)

    def fetch_failures(self) -> pd.DataFrame:
        """FDIC failed-bank list (every failure since Oct 2000): Bank Name, Cert, Closing Date, ..."""
        def _fetch():
            resp = self.session.get(FDIC_FAILURES_CSV_URL, timeout=60, headers={"User-Agent": "systemic-risk-research"})
            resp.raise_for_status()
            # The CSV is cp1252-encoded and every header carries a trailing
            # non-breaking space (0xA0); decode explicitly and clean headers.
            return resp.content.decode("cp1252", errors="replace")

        text = self.cache.get_or_fetch("fdic_failures", "csv", _fetch, ttl_seconds=7 * 86400)
        df = pd.read_csv(io.StringIO(text))
        df.columns = [re.sub(r"[^A-Za-z ]", "", c).strip() for c in df.columns]
        df["Closing Date"] = pd.to_datetime(df["Closing Date"], format="%d-%b-%y", errors="coerce")
        return df


def build_capital_pillar(banks, dates: pd.DatetimeIndex, cache_dir: str, lag_days: int,
                         client: Optional[FDICClient] = None, verbose: bool = True):
    """Returns (array [N, T, F_cap], quarterly_frames dict) aligned point-in-time to `dates`."""
    client = client or FDICClient(cache_dir)
    arr = np.full((len(banks), len(dates), len(CAPITAL_FEATURES)), np.nan, dtype=np.float64)
    quarterly = {}
    for i, bank in enumerate(banks):
        q = compute_camels_ratios(client.fetch_call_reports(bank.cert))
        quarterly[bank.ticker] = q
        arr[i] = align_point_in_time(q, dates, lag_days).to_numpy(dtype=np.float64)
        if verbose:
            print(f"  [{i + 1:>2}/{len(banks)}] {bank.ticker:<5} CERT {bank.cert:<6} {len(q):>3} quarterly reports")
    return arr, quarterly
