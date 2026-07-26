"""
data/real_data_loader.py
=========================
A real-data `MarketDataProvider` implementation, built to satisfy the
exact same interface as `SyntheticMarketDataProvider` in data_loader.py
so it's a drop-in replacement: everything downstream (feature_pyramid.py,
causal_discovery.py, train.py) works unchanged, whichever provider you
point it at.

IMPORTANT -- read before relying on this
------------------------------------------
This sandbox's bash tool can only reach a small package-registry
allowlist (pypi, npm, github, etc.), not fdic.gov, stlouisfed.org, or
stooq.com. Every URL and field name below was verified through live
web research (fetching the actual pages/CSVs), not recalled from
training data, but I could NOT execute an end-to-end live download and
parse the way the synthetic pipeline was tested in this sandbox. Run
`python -m data.real_data_loader` yourself (on a machine with normal
internet access) before trusting this for anything real -- it prints a
smoke test for one bank at the bottom of this file. Treat exceptions
and empty results as "verify this endpoint/field is still current"
rather than a bug in your setup.

Data sources (each free, no API key required as of this writing)
--------------------------------------------------------------------
  * Bank failure labels: FDIC's public failed-bank list --
    https://www.fdic.gov/bank-failures/download-data.csv
    Columns confirmed live: Bank Name, City, State, Cert,
    Acquiring Institution, Closing Date, Fund. Covers every US bank
    failure since October 2000, including Silicon Valley Bank
    (Cert 24735, closed 2023-03-10), Signature Bank (Cert 57053,
    closed 2023-03-12), and First Republic Bank (Cert 59017, closed
    2023-05-01) -- exactly the labels the SVB case study needs, and a
    REAL (not synthetic-quantile) label for the broader benchmark in
    bullet 2: distress = "this institution failed within horizon_days
    of this date," full stop.

  * Traditional layer (balance-sheet ratios): FDIC BankFind Suite API
    -- https://banks.data.fdic.gov/api/financials and .../institutions
    Confirmed field names: CERT, REPDTE, ASSET, DEP, NETINC, ROA, ROE,
    EQ. NOTE: the original synthetic schema's six traditional columns
    (CET1 ratio, leverage ratio, LCR, NSFR, ROA, NPL ratio) assume
    Basel III fields I could NOT confirm exact names for in this
    session (LCR/NSFR/CET1/NPL are not obviously present in the base
    financials endpoint under those names). Rather than guess a field
    name that might silently return nothing, this provider substitutes
    six ratios computed ONLY from the confirmed fields (see
    `_TRADITIONAL_COLUMNS` below) and documents the substitution
    explicitly. If you need literal Basel III CET1/LCR/NSFR, check
    https://api.fdic.gov/banks/institution_properties.yaml for the
    current field names and extend `_fetch_financials`.

  * Macro layer: FRED's no-auth-key CSV gateway --
    https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES_ID
    Series used: VIXCLS (VIX), DGS10 & DGS2 (10y/2y Treasury yields,
    combined into the 10y-2y spread), BAMLH0A0HYM2 (ICE BofA High
    Yield credit spread, used in place of the TED spread -- FRED
    discontinued TEDRATE in 2022 as LIBOR was phased out; verify this
    substitution still matches your intent). No credit-to-GDP gap
    substitute is wired up here -- BIS publishes one but it's quarterly
    and not in a simple no-key CSV form; left as a documented TODO.

  * Market layer: stooq.com's CSV endpoint --
    https://stooq.com/q/d/l/?s=TICKER.US&i=d
    No CDS-spread or options-implied-vol free source was found in this
    session (those are Bloomberg/Markit/OPRA-licensed data in
    practice). This provider computes a REALIZED volatility proxy
    (rolling std of daily returns) in place of implied vol, and does
    NOT populate a CDS-spread-equivalent column (left as zeros with a
    clear comment) -- note this substitution if you cite results.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import requests
except ImportError as e:  # pragma: no cover
    raise ImportError("real_data_loader.py needs `requests`: pip install requests") from e

from config import DataConfig, FeatureDims
from data.data_loader import MarketDataProvider, RawPanel

FDIC_FAILURES_CSV_URL = "https://www.fdic.gov/bank-failures/download-data.csv"
FDIC_API_BASE = "https://banks.data.fdic.gov/api"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
STOOQ_CSV_URL = "https://stooq.com/q/d/l/"
# Confirmed live this session (via www.bis.org/statistics/full_data_sets.htm):
# a free, no-key, quarterly-updated zipped CSV of the BIS's official
# credit-to-GDP gap series -- this fills in the column the earlier
# version of this file left as a documented zero placeholder ("no
# simple no-key CSV form was found"). "Flat" format (one row per
# country/period/value) is used because it's the simplest to filter
# down to the US series without needing SDMX/multi-index CSV parsing.
BIS_CREDIT_GAP_CSV_URL = "https://data.bis.org/static/bulk/WS_CREDIT_GAP_csv_flat.zip"

# Substituted for the synthetic schema's Basel-III-named columns (see
# module docstring): every entry here is computable from FDIC's
# CONFIRMED financials fields (ASSET, DEP, NETINC, ROA, ROE, EQ).
_TRADITIONAL_COLUMNS = [
    "equity_to_assets",      # leverage-ratio proxy (EQ / ASSET)
    "roa",                    # return on assets, as reported
    "roe",                    # return on equity, as reported
    "netinc_to_assets",       # net income / assets (redundant with ROA in most reporting, kept as a cross-check)
    "deposit_to_assets",      # funding-mix proxy: how deposit-reliant the balance sheet is
    "qoq_asset_growth",       # quarter-over-quarter asset growth (rapid growth is a classic pre-failure signal, e.g. SVB)
]

FRED_MACRO_SERIES = {
    "vix": "VIXCLS",
    "dgs10": "DGS10",
    "dgs2": "DGS2",
    "credit_spread": "BAMLH0A0HYM2",  # substitute for TED spread; see module docstring
}


@dataclass
class InstitutionSpec:
    """One institution the real-data provider will pull. `cert` is the
    FDIC certificate number for the insured depository (NOT the same
    as the holding company's stock ticker); `ticker` is the market
    ticker used for the stooq price pull. Set `failure_date` if known
    (from the FDIC failed-bank CSV) -- leave None for institutions
    that never failed."""
    name: str
    cert: str
    ticker: str
    failure_date: Optional[str] = None  # "YYYY-MM-DD"


class RealBankDataProvider(MarketDataProvider):
    """
    Real-data MarketDataProvider. Construct with an explicit list of
    `InstitutionSpec` (see `svb_case_study.py` for a worked example)
    rather than a bare ticker list, since real institutions need a
    CERT number to query FDIC data and, for failed institutions, a
    known failure date to build a REAL (not synthetic-quantile) label.
    """

    def __init__(
        self,
        cfg: DataConfig,
        feat_dims: FeatureDims,
        institutions: List[InstitutionSpec],
        start_date: str,
        end_date: str,
        session: Optional["requests.Session"] = None,
    ):
        self.cfg = cfg
        self.feat_dims = feat_dims
        self.institutions = institutions
        self.start_date = start_date
        self.end_date = end_date
        self.session = session or requests.Session()

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def load(self) -> RawPanel:
        dates = pd.bdate_range(start=self.start_date, end=self.end_date)
        t = len(dates)
        n = len(self.institutions)

        traditional = np.zeros((n, t, self.feat_dims.traditional))
        market = np.zeros((n, t, self.feat_dims.market))
        labels = np.zeros((n, t), dtype=np.int64)

        for i, inst in enumerate(self.institutions):
            print(f"  [{i + 1}/{n}] fetching {inst.name} (CERT {inst.cert}, ticker {inst.ticker}) ...")
            fin_df = self._fetch_financials(inst.cert)
            traditional[i] = self._align_traditional(fin_df, dates)

            price_df = self._fetch_stooq_prices(inst.ticker)
            market[i] = self._align_market(price_df, dates)

            if inst.failure_date is not None:
                labels[i] = self._build_failure_label(dates, inst.failure_date)

        macro = self._fetch_macro(dates)

        return RawPanel(
            tickers=[inst.ticker for inst in self.institutions],
            dates=dates,
            traditional=traditional,
            market=market,
            macro=macro,
            labels=labels,
            traditional_columns=list(_TRADITIONAL_COLUMNS),
            market_columns=["daily_return", "realized_vol_10d", "realized_vol_30d",
                             "bid_ask_spread_proxy", "cds_spread_placeholder"],
        )

    # ------------------------------------------------------------------ #
    # FDIC: failed-bank list (verified live, see module docstring)
    # ------------------------------------------------------------------ #
    @staticmethod
    def fetch_failed_banks() -> pd.DataFrame:
        """
        Downloads and parses the full FDIC failed-bank list. Useful for
        building the broader bullet-2 benchmark universe (every US bank
        failure since Oct 2000 as a real positive-class example) beyond
        the small SVB case-study set.
        """
        resp = requests.get(FDIC_FAILURES_CSV_URL, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        # The live CSV embeds a U+FEFF (BOM) character after EVERY column
        # header, not just once at the file start -- confirmed by fetching
        # and byte-inspecting the actual response; plain .strip() does NOT
        # remove U+FEFF since it isn't standard whitespace, so this silently
        # broke every df["Closing Date"]-style lookup until fixed here.
        df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
        df["Closing Date"] = pd.to_datetime(df["Closing Date"], format="%d-%b-%y", errors="coerce")
        return df

    # ------------------------------------------------------------------ #
    # FDIC: look up a CERT by institution name (for control/comparison
    # banks where you don't already have a confirmed CERT from the
    # failed-bank list -- see svb_case_study.py for usage)
    # ------------------------------------------------------------------ #
    def lookup_cert_by_name(self, name_query: str, active_only: bool = True) -> Optional[Tuple[str, str]]:
        """
        Queries the FDIC institutions endpoint by name and returns
        (CERT, matched_name) for the LARGEST active institution
        matching the query, or None if nothing matched. Use this
        instead of guessing a CERT number by hand -- a wrong hardcoded
        CERT would silently pull the wrong institution's data with no
        error. Print and sanity-check `matched_name` before trusting
        the result; bank holding-company structures are messy enough
        (multiple subsidiary charters, name changes, mergers) that an
        automated top-match isn't guaranteed correct for every name.
        """
        filters = f'NAME:"{name_query}"' + (" AND ACTIVE:1" if active_only else "")
        url = (
            f"{FDIC_API_BASE}/institutions"
            f"?filters={filters}&fields=CERT,NAME,ACTIVE,ASSET"
            f"&sort_by=ASSET&sort_order=DESC&limit=5&format=json"
        )
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            records = [row["data"] for row in payload.get("data", [])]
            if not records:
                print(f"    WARNING: no institution match found for name query '{name_query}'")
                return None
            top = records[0]
            return str(top["CERT"]), top["NAME"]
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: CERT lookup failed for '{name_query}': {e}")
            return None

    # ------------------------------------------------------------------ #
    # FDIC: institution financials
    # ------------------------------------------------------------------ #
    def _fetch_financials(self, cert: str) -> pd.DataFrame:
        fields = "CERT,REPDTE,ASSET,DEP,NETINC,ROA,ROE,EQ"
        url = (
            f"{FDIC_API_BASE}/financials"
            f"?filters=CERT:{cert}"
            f"&fields={fields}"
            f"&sort_by=REPDTE&sort_order=ASC&limit=10000&format=json"
        )
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            records = [row["data"] for row in payload.get("data", [])]
            if not records:
                print(f"    WARNING: no financials returned for CERT {cert}; check the field names "
                      f"against https://api.fdic.gov/banks/institution_properties.yaml")
                return pd.DataFrame(columns=["CERT", "REPDTE", "ASSET", "DEP", "NETINC", "ROA", "ROE", "EQ"])
            df = pd.DataFrame(records)
            df["REPDTE"] = pd.to_datetime(df["REPDTE"], format="%Y%m%d", errors="coerce")
            return df.sort_values("REPDTE")
        except Exception as e:  # noqa: BLE001 -- network call, degrade gracefully rather than crash the whole panel
            print(f"    WARNING: financials fetch failed for CERT {cert}: {e}")
            return pd.DataFrame(columns=["CERT", "REPDTE", "ASSET", "DEP", "NETINC", "ROA", "ROE", "EQ"])

    def _align_traditional(self, fin_df: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        FDIC financials are QUARTERLY; forward-fill each quarter's
        reported ratios across the daily date grid (the value reported
        in a quarter is the best available estimate of the bank's
        condition until the next filing updates it -- this is the same
        forward-fill convention real analysts use for daily monitoring
        against quarterly fundamentals).
        """
        f = self.feat_dims.traditional
        out = np.full((len(dates), f), np.nan)
        if fin_df.empty:
            return np.nan_to_num(out, nan=0.0)

        fin_df = fin_df.copy()
        fin_df["equity_to_assets"] = fin_df["EQ"] / fin_df["ASSET"].replace(0, np.nan)
        fin_df["roa"] = fin_df["ROA"]
        fin_df["roe"] = fin_df["ROE"]
        fin_df["netinc_to_assets"] = fin_df["NETINC"] / fin_df["ASSET"].replace(0, np.nan)
        fin_df["deposit_to_assets"] = fin_df["DEP"] / fin_df["ASSET"].replace(0, np.nan)
        fin_df["qoq_asset_growth"] = fin_df["ASSET"].pct_change()

        fin_indexed = fin_df.set_index("REPDTE")[_TRADITIONAL_COLUMNS]
        daily = fin_indexed.reindex(dates, method="ffill")
        daily = daily.bfill()  # cover any leading days before the first available filing
        return np.nan_to_num(daily.to_numpy(dtype=float), nan=0.0)

    # ------------------------------------------------------------------ #
    # stooq: market prices
    # ------------------------------------------------------------------ #
    def _fetch_stooq_prices(self, ticker: str) -> pd.DataFrame:
        url = f"{STOOQ_CSV_URL}?s={ticker}.US&i=d"
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if "Date" not in df.columns or df.empty:
                print(f"    WARNING: no stooq price data for {ticker} (delisted tickers often need a "
                      f"different source for their final trading days -- check manually)")
                return pd.DataFrame(columns=["Date", "Close"])
            df["Date"] = pd.to_datetime(df["Date"])
            return df
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: stooq fetch failed for {ticker}: {e}")
            return pd.DataFrame(columns=["Date", "Close"])

    def _align_market(self, price_df: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Columns: [daily_return, realized_vol_10d, realized_vol_30d,
                   bid_ask_spread_proxy, cds_spread_placeholder]
        No free CDS-spread or options-implied-vol source was available
        (see module docstring) -- realized volatility (rolling std of
        returns) stands in for implied vol, and the CDS-spread column
        is left at zero with that fact preserved explicitly rather than
        silently faked, so it's visible in the data itself, not just a
        comment, if you inspect the tensor.
        """
        f = self.feat_dims.market
        out = np.zeros((len(dates), f))
        if price_df.empty:
            return out

        price_df = price_df.set_index("Date").reindex(dates, method="ffill")
        ret = price_df["Close"].pct_change().fillna(0.0)
        vol10 = ret.rolling(10, min_periods=2).std().fillna(0.0) * 100
        vol30 = ret.rolling(30, min_periods=2).std().fillna(0.0) * 100
        high_low_spread = ((price_df.get("High", price_df["Close"]) - price_df.get("Low", price_df["Close"]))
                            / price_df["Close"].replace(0, np.nan)).fillna(0.0) * 100

        out[:, 0] = ret.to_numpy()
        out[:, 1] = vol10.to_numpy()
        out[:, 2] = vol30.to_numpy()
        out[:, 3] = high_low_spread.to_numpy()
        out[:, 4] = 0.0  # CDS-spread placeholder -- no free source found; see docstring
        return out

    # ------------------------------------------------------------------ #
    # FRED: macro series
    # ------------------------------------------------------------------ #
    def _fetch_fred_series(self, series_id: str) -> pd.Series:
        url = f"{FRED_CSV_URL}?id={series_id}"
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            date_col = df.columns[0]
            value_col = series_id if series_id in df.columns else df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col])
            series = pd.to_numeric(df[value_col], errors="coerce")
            series.index = df[date_col]
            return series
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: FRED fetch failed for {series_id}: {e}")
            return pd.Series(dtype=float)

    def _fetch_macro(self, dates: pd.DatetimeIndex) -> np.ndarray:
        f = self.feat_dims.macro
        out = np.zeros((len(dates), f))

        vix = self._fetch_fred_series(FRED_MACRO_SERIES["vix"]).reindex(dates, method="ffill")
        dgs10 = self._fetch_fred_series(FRED_MACRO_SERIES["dgs10"]).reindex(dates, method="ffill")
        dgs2 = self._fetch_fred_series(FRED_MACRO_SERIES["dgs2"]).reindex(dates, method="ffill")
        credit_spread = self._fetch_fred_series(FRED_MACRO_SERIES["credit_spread"]).reindex(dates, method="ffill")
        credit_gap = self._fetch_bis_credit_gap(dates)

        out[:, 0] = vix.bfill().fillna(0.0).to_numpy()
        out[:, 1] = (dgs10 - dgs2).bfill().fillna(0.0).to_numpy()
        out[:, 2] = credit_spread.bfill().fillna(0.0).to_numpy()
        out[:, 3] = credit_gap
        return out

    def _fetch_bis_credit_gap(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        US credit-to-GDP gap, forward-filled onto the daily date grid
        (the series itself is QUARTERLY, same forward-fill convention
        as `_align_traditional`'s quarterly FDIC financials -- the
        last-published gap value is the best available reading until
        the next quarter's release updates it).

        Column-name caveat: the exact column names in BIS's "flat" CSV
        export (REF_AREA vs. reference_area, OBS_VALUE vs. value, etc.)
        were NOT independently confirmed against the actual CSV content
        in this session -- only the download URL itself was confirmed
        live (see BIS_CREDIT_GAP_CSV_URL above, verified via
        www.bis.org/statistics/full_data_sets.htm). This method
        searches for plausible column names defensively and prints a
        clear diagnostic if none match, rather than silently returning
        zeros with no explanation. Run `python -m data.real_data_loader`
        yourself and check the printed column names against what
        actually comes back before trusting this for a real run.
        """
        try:
            resp = self.session.get(BIS_CREDIT_GAP_CSV_URL, timeout=60)
            resp.raise_for_status()
            import zipfile
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
                with zf.open(csv_name) as f:
                    df = pd.read_csv(f)
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: BIS credit-to-GDP gap fetch/unzip failed: {e}; column stays 0. "
                  f"Verify {BIS_CREDIT_GAP_CSV_URL} is still current.")
            return np.zeros(len(dates))

        df.columns = [c.strip() for c in df.columns]
        area_col = next((c for c in df.columns if c.upper() in ("REF_AREA", "REFERENCE_AREA", "COUNTRY", "BORROWERS_CTY")), None)
        value_col = next((c for c in df.columns if c.upper() in ("OBS_VALUE", "VALUE")), None)
        time_col = next((c for c in df.columns if c.upper() in ("TIME_PERIOD", "PERIOD", "DATE")), None)

        if not (area_col and value_col and time_col):
            print(f"    WARNING: could not identify BIS CSV columns automatically (found columns: "
                  f"{list(df.columns)[:15]}...); column stays 0. Inspect the CSV manually and update "
                  f"the candidate names in _fetch_bis_credit_gap.")
            return np.zeros(len(dates))

        us_rows = df[df[area_col].astype(str).str.upper().isin(["US", "USA", "UNITED STATES"])]
        if us_rows.empty:
            print(f"    WARNING: no US rows found in BIS credit-gap CSV under column '{area_col}' "
                  f"(sample values: {df[area_col].unique()[:10]}); column stays 0.")
            return np.zeros(len(dates))

        us_rows = us_rows.copy()
        us_rows[time_col] = pd.PeriodIndex(us_rows[time_col].astype(str), freq="Q").to_timestamp()
        series = us_rows.set_index(time_col)[value_col].sort_index()
        series = pd.to_numeric(series, errors="coerce")
        aligned = series.reindex(dates, method="ffill").bfill().fillna(0.0)
        return aligned.to_numpy()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_failure_label(dates: pd.DatetimeIndex, failure_date: str, horizon_days: int = 10) -> np.ndarray:
        """
        REAL label, not a synthetic quantile threshold: 1 for every
        trading day within `horizon_days` BEFORE the institution's
        actual recorded FDIC closing date, 0 everywhere else
        (including after the closing date -- the institution no longer
        exists as itself past that point, so there's nothing to predict
        forward from).
        """
        fdate = pd.Timestamp(failure_date)
        labels = np.zeros(len(dates), dtype=np.int64)
        for idx, d in enumerate(dates):
            days_before = (fdate - d).days
            if 0 <= days_before <= horizon_days:
                labels[idx] = 1
        return labels


if __name__ == "__main__":
    # Smoke test: fetch everything for Silicon Valley Bank alone and
    # print shapes + a few sample values. Run this FIRST on a machine
    # with real internet access before trusting any larger pull -- see
    # the module docstring for why this sandbox couldn't run it itself.
    from config import CONFIG

    svb = InstitutionSpec(name="Silicon Valley Bank", cert="24735", ticker="SIVB", failure_date="2023-03-10")
    provider = RealBankDataProvider(
        CONFIG.data, CONFIG.feature_dims, institutions=[svb],
        start_date="2022-06-01", end_date="2023-03-10",
    )
    panel = provider.load()
    print(f"\ntraditional shape={panel.traditional.shape} (expect [1, T, 6], columns={_TRADITIONAL_COLUMNS})")
    print(f"market shape={panel.market.shape} (expect [1, T, 5])")
    print(f"macro shape={panel.macro.shape} (expect [T, 4])")
    print(f"positive label days={panel.labels.sum()} (expect exactly {min(11, panel.labels.shape[1])}, "
          f"the trading days in the 10-day window before 2023-03-10)")
    print(f"last 5 days of traditional data:\n{panel.traditional[0, -5:]}")
