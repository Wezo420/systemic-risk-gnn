"""
systemic_risk/data/universe.py
==============================
The bank universe: every graph node, with the identifiers needed to pull
each of the four data pillars for it.

Why a curated, verified list (and not an automated search)
------------------------------------------------------------
Each node needs three different identifiers that are NOT mechanically
linked to one another:

* the Tiingo price symbol of the listed holding company. Delisted firms
  trade under post-bankruptcy symbols, e.g. SVB Financial -> ``SIVBQ`` and
  First Republic -> ``FRCB``; tickers also get reused (``WM`` is now Waste
  Management, not Washington Mutual);
* the FDIC certificate number (CERT) of the lead insured bank, which is
  where call-report (CAMELS) data lives;
* the earnings-call transcript symbol used by the transcript corpus.

Fuzzy automatic matching gets these wrong silently, and even exact symbols
can point at the wrong company: during verification ``INTG`` turned out to be
InterGroup Corp (not Integra Bank), ``IMBIQ``'s history does not show
IndyMac's 2008 collapse, and ``STI`` only carries the post-2024 reuse of the
SunTrust ticker. Those three were therefore excluded. Every entry below was
checked on 2026-12-05 against (a) Tiingo's supported-ticker list and its
date coverage, and (b) the FDIC BankFind ``institutions`` endpoint, by
CERT, confirming legal name, state and holding company. Failure dates come
from the FDIC failed-bank list.

Survivorship bias
-----------------
Banks that failed or disappeared are included (and become inactive in
the graph after their last trading day), so the model is evaluated on
the universe as it existed at each date rather than only on today's
survivors. Coverage is limited by what free data still exists: several
2008-2010 failures (Washington Mutual, Colonial, Downey, UCBH, ...) have
no reliable free price history and are therefore absent; seven listed
failures remain (Corus, Columbia River, First Regional, SVB, Signature,
First Republic, Republic First). This is documented as a
limitation in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class BankSpec:
    ticker: str                     # display ticker used throughout the code and reports
    tiingo_symbol: str              # symbol under which Tiingo serves the price history
    cert: int                       # FDIC certificate of the lead insured bank (call reports)
    name: str                       # lead bank legal name (as registered with the FDIC)
    failure_date: Optional[str] = None      # FDIC closing date, if the bank failed
    transcript_symbol: Optional[str] = None  # symbol in the transcript corpus (None = not covered)
    group: str = "regional"         # "large", "regional", "custody" or "failed" (reporting only)


# fmt: off
UNIVERSE: List[BankSpec] = [
    # ---- Large / money-centre banks ---------------------------------------
    BankSpec("JPM",  "JPM",  628,   "JPMorgan Chase Bank, National Association", None, "JPM", "large"),
    BankSpec("BAC",  "BAC",  3510,  "Bank of America, National Association",     None, "BAC", "large"),
    BankSpec("WFC",  "WFC",  3511,  "Wells Fargo Bank, National Association",    None, "WFC", "large"),
    BankSpec("C",    "C",    7213,  "Citibank, National Association",            None, "C",   "large"),
    BankSpec("USB",  "USB",  6548,  "U.S. Bank National Association",            None, "USB", "large"),
    BankSpec("PNC",  "PNC",  6384,  "PNC Bank, National Association",            None, "PNC", "large"),
    BankSpec("TFC",  "TFC",  9846,  "Truist Bank (formerly Branch Banking and Trust)", None, "TFC", "large"),
    BankSpec("COF",  "COF",  4297,  "Capital One, National Association",         None, "COF", "large"),
    BankSpec("STT",  "STT",  14,    "State Street Bank and Trust Company",       None, "STT", "custody"),
    BankSpec("NTRS", "NTRS", 913,   "The Northern Trust Company",                None, "NTRS", "custody"),
    # ---- Regional banks -----------------------------------------------------
    BankSpec("KEY",  "KEY",  17534, "KeyBank National Association",              None, "KEY"),
    BankSpec("RF",   "RF",   12368, "Regions Bank",                              None, "RF"),
    BankSpec("FITB", "FITB", 6672,  "Fifth Third Bank, National Association",    None, "FITB"),
    BankSpec("HBAN", "HBAN", 6560,  "The Huntington National Bank",              None, "HBAN"),
    BankSpec("MTB",  "MTB",  588,   "Manufacturers and Traders Trust Company",   None, "MTB"),
    BankSpec("ZION", "ZION", 2270,  "Zions Bancorporation, N.A.",                None, "ZION"),
    BankSpec("CMA",  "CMA",  983,   "Comerica Bank",                             None, "CMA"),
    BankSpec("FHN",  "FHN",  4977,  "First Horizon Bank",                        None, "FHN"),
    BankSpec("SNV",  "SNV",  873,   "Synovus Bank",                              None, "SNV"),
    BankSpec("CFG",  "CFG",  57957, "Citizens Bank, National Association",       None, "CFG"),
    BankSpec("BPOP", "BPOP", 34968, "Banco Popular de Puerto Rico"),
    BankSpec("FBP",  "FBP",  30387, "FirstBank Puerto Rico"),
    BankSpec("WAL",  "WAL",  57512, "Western Alliance Bank"),
    BankSpec("PACW", "PACW", 24045, "Pacific Western Bank (now Banc of California)"),
    BankSpec("EWBC", "EWBC", 31628, "East West Bank"),
    BankSpec("CFR",  "CFR",  5510,  "Frost Bank"),
    BankSpec("BOKF", "BOKF", 4214,  "BOKF, National Association"),
    BankSpec("VLY",  "VLY",  9396,  "Valley National Bank"),
    BankSpec("FNB",  "FNB",  7888,  "First National Bank of Pennsylvania"),
    BankSpec("ASB",  "ASB",  5296,  "Associated Bank, National Association"),
    BankSpec("CBSH", "CBSH", 24998, "Commerce Bank"),
    BankSpec("FULT", "FULT", 7551,  "Fulton Bank, National Association"),
    BankSpec("WBS",  "WBS",  18221, "Webster Bank, National Association"),
    BankSpec("HWC",  "HWC",  12441, "Hancock Whitney Bank"),
    BankSpec("OZK",  "OZK",  110,   "Bank OZK"),
    BankSpec("SBCF", "SBCF", 131,   "Seacoast National Bank"),
    BankSpec("PB",   "PB",   16835, "Prosperity Bank"),
    BankSpec("CATY", "CATY", 18503, "Cathay Bank"),
    BankSpec("HOPE", "HOPE", 26610, "Bank of Hope"),
    BankSpec("CUBI", "CUBI", 34444, "Customers Bank"),
    BankSpec("BKU",  "BKU",  58979, "BankUnited, National Association"),
    # ---- Publicly traded banks that FAILED (FDIC closing dates) -------------
    BankSpec("CORS", "CORSQ", 13693, "Corus Bank, National Association",    "2009-09-11", None,   "failed"),
    BankSpec("CBBO", "CBBO",  22469, "Columbia River Bank",                 "2010-01-22", None,   "failed"),
    BankSpec("FRGB", "FRGBQ", 23011, "First Regional Bank",                 "2010-01-29", None,   "failed"),
    BankSpec("SIVB", "SIVBQ", 24735, "Silicon Valley Bank",                 "2023-03-10", "SIVB", "failed"),
    BankSpec("SBNY", "SBNY",  57053, "Signature Bank",                      "2023-03-12", "SBNY", "failed"),
    BankSpec("FRC",  "FRCB",  59017, "First Republic Bank",                 "2023-05-01", "FRC",  "failed"),
    BankSpec("FRBK", "FRBKQ", 27332, "Republic Bank (Republic First Bancorp)", "2024-04-26", None, "failed"),
]
# fmt: on


def get_universe(tickers: Optional[List[str]] = None) -> List[BankSpec]:
    """Full universe, or the subset whose display tickers are listed (order preserved)."""
    if tickers is None:
        return list(UNIVERSE)
    by_ticker = {b.ticker: b for b in UNIVERSE}
    missing = [t for t in tickers if t not in by_ticker]
    if missing:
        raise KeyError(f"Unknown tickers (not in the verified universe): {missing}")
    return [by_ticker[t] for t in tickers]
