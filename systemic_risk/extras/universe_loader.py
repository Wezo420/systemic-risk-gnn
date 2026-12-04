"""
data/universe_loader.py
=========================
Resolves the bank UNIVERSE (which institutions are graph nodes)
dynamically from live regulatory data, instead of `config.py`'s
hardcoded 20-ticker list. Two capabilities:

  1. `top_bank_holding_companies(n)` -- pulls the largest N active
     FDIC-insured institutions by total assets from FDIC BankFind
     (the exact same free, no-key endpoint `real_data_loader.py`
     already uses for financials), so the universe reflects the
     CURRENT largest institutions rather than a list someone typed
     out once and never revisited.

  2. `resolve_ticker` -- maps an FDIC institution name to a public
     equity ticker via SEC's `company_tickers.json` (see
     data/edgar_loader.py for the same file used there), with a small,
     explicitly hand-verified override table for the handful of
     money-center banks whose FDIC-registered subsidiary name doesn't
     fuzzy-match their public parent's name well (e.g. FDIC's "JPMorgan
     Chase Bank, National Association" vs. the publicly traded
     "JPMorgan Chase & Co." / ticker JPM) -- automated name-matching
     between a bank's INSURED DEPOSITORY entity and its PUBLICLY
     TRADED holding company is inherently approximate (this is the
     same caveat `real_data_loader.RealBankDataProvider.lookup_cert_by_name`
     already documents), so every match is printed for a manual sanity
     check rather than silently trusted.

This also fixes a real inconsistency in the ORIGINAL svb_case_study.py:
its module-level comment claimed control-bank CERTs were "resolved by
name at runtime" via `RealBankDataProvider.lookup_cert_by_name`, but
the code directly below that comment was a hardcoded tuple list that
never actually called it. `build_case_study_institutions()` (see the
updated svb_case_study.py) now genuinely calls the dynamic lookup,
using this module's override table only as a documented, offline-safe
fallback when the live API is unreachable -- not as the primary path.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional

try:
    import requests
except ImportError as e:  # pragma: no cover
    raise ImportError("data/universe_loader.py needs `requests`: pip install requests") from e

from systemic_risk.extras.edgar_loader import SecEdgarFilingProvider
from systemic_risk.data.cache import DiskCache

FDIC_API_BASE = "https://api.fdic.gov/banks"

# Corporate-entity suffixes that appear in FDIC's legal-entity names but
# never in a holding company's public-market name, stripped before
# fuzzy matching so "JPMorgan Chase Bank, National Association" and
# "JPMorgan Chase & Co." share enough token overlap to match.
_SUFFIXES_TO_STRIP = [
    "national association", "n.a.", "national bank", "n.b.", "bank and trust",
    "trust company", "trust co", "bank", "corporation", "corp", "incorporated",
    "inc", "company", "co", "&", ",", ".",
]

# Hand-verified overrides for institutions whose FDIC legal name and
# public holding-company name diverge enough that automated fuzzy
# matching is unreliable. Kept intentionally small -- this is a safety
# net for the handful of systemically important names this project's
# default universe centers on, NOT a substitute for verifying
# `resolve_ticker`'s output on any newly added institution.
KNOWN_TICKER_OVERRIDES = {
    "628": "JPM",     # JPMorgan Chase Bank, National Association
    "3510": "BAC",    # Bank of America, National Association
    "3511": "WFC",    # Wells Fargo Bank, National Association
    "6548": "USB",    # U.S. Bank National Association
    "24735": "SIVB",  # Silicon Valley Bank (failed 2023-03-10)
    "57053": "SBNY",  # Signature Bank (failed 2023-03-12)
    "59017": "FRC",   # First Republic Bank (failed 2023-05-01)
}


@dataclass
class ResolvedInstitution:
    cert: str
    fdic_name: str
    total_assets_thousands: float
    ticker: Optional[str]
    match_confidence: float  # 0-1, 1.0 for a KNOWN_TICKER_OVERRIDES hit


class DynamicBankUniverseProvider:
    """
    Pulls the current largest FDIC-insured institutions and resolves
    each to a public ticker where possible, for use as the GNN's graph
    node universe -- a dynamic replacement for config.py's hardcoded
    `DataConfig.tickers` list.
    """

    def __init__(self, session: Optional["requests.Session"] = None, cache_dir: str = "./data_cache"):
        self.session = session or requests.Session()
        self.cache = DiskCache(cache_dir=f"{cache_dir}/http_cache")
        self.edgar = SecEdgarFilingProvider(session=self.session, cache_dir=cache_dir)

    # ------------------------------------------------------------------ #
    def top_bank_holding_companies(self, n: int = 20, active_only: bool = True) -> List[dict]:
        """
        Largest `n` FDIC-insured institutions by total assets. Returns
        raw FDIC records (CERT, NAME, ASSET) -- pass through
        `resolve_universe` to also attach public tickers.
        """
        filters = "ACTIVE:1" if active_only else ""
        url = (
            f"{FDIC_API_BASE}/institutions"
            f"?filters={filters}&fields=CERT,NAME,ASSET"
            f"&sort_by=ASSET&sort_order=DESC&limit={n}&format=json"
        )

        def _fetch():
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            return [row["data"] for row in payload.get("data", [])]

        try:
            return self.cache.get_or_fetch("fdic_top_institutions", url, _fetch, ttl_seconds=7 * 24 * 3600)
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: failed to fetch top FDIC institutions: {e}")
            return []

    # ------------------------------------------------------------------ #
    def resolve_ticker(self, cert: str, fdic_name: str) -> "tuple[Optional[str], float]":
        """
        Returns (ticker, confidence) for an FDIC institution. Checks
        the hand-verified override table first (confidence=1.0), then
        falls back to fuzzy name matching against SEC's ticker->name
        map (confidence = SequenceMatcher ratio on normalized names).
        A None ticker means no confident match was found -- the
        institution can still be used in a real-data panel (FDIC
        financials + FDIC failure labels don't need a ticker), it just
        won't have a stooq market-price series (see real_data_loader.py's
        `_fetch_stooq_prices`, which needs a ticker).
        """
        if cert in KNOWN_TICKER_OVERRIDES:
            return KNOWN_TICKER_OVERRIDES[cert], 1.0

        ticker_map = self.edgar._load_ticker_map()  # {TICKER: CIK}; we need the reverse (name search)
        if not ticker_map:
            return None, 0.0

        # SEC's company_tickers.json doesn't give us company titles
        # directly from `_load_ticker_map` (it collapses to ticker->CIK
        # for edgar_loader's use case) -- refetch the raw payload once
        # here to get titles for fuzzy matching. Cached by edgar_loader
        # already, so this is not a second network round-trip.
        titles = self._load_cik_titles()
        normalized_target = _normalize_name(fdic_name)

        best_ticker, best_score = None, 0.0
        for ticker, title in titles.items():
            score = SequenceMatcher(None, normalized_target, _normalize_name(title)).ratio()
            if score > best_score:
                best_ticker, best_score = ticker, score

        # Require a reasonably high similarity before trusting an
        # automated match -- below this, a wrong ticker would silently
        # pull the wrong institution's market data (same risk
        # `RealBankDataProvider.lookup_cert_by_name`'s docstring warns
        # about), so we'd rather return "no match" than guess.
        if best_score < 0.55:
            return None, best_score
        return best_ticker, best_score

    def _load_cik_titles(self) -> dict:
        def _fetch():
            resp = self.session.get("https://www.sec.gov/files/company_tickers.json", timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            return {row["ticker"].upper(): row["title"] for row in payload.values()}

        try:
            return self.cache.get_or_fetch("sec_ticker_titles", "company_tickers.json", _fetch,
                                            ttl_seconds=7 * 24 * 3600)
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: failed to load SEC ticker titles for fuzzy matching: {e}")
            return {}

    # ------------------------------------------------------------------ #
    def resolve_universe(self, n: int = 20) -> List[ResolvedInstitution]:
        """
        Full pipeline: top-N FDIC institutions by assets -> resolved
        tickers. PRINTS every match (ticker + confidence) for manual
        sanity-checking before use, same convention as
        `lookup_cert_by_name` in real_data_loader.py -- automated
        institution matching should always be spot-checked before a
        real run, not trusted blindly.
        """
        raw = self.top_bank_holding_companies(n=n)
        resolved = []
        print(f"Resolving tickers for top {len(raw)} FDIC institutions by assets ...")
        for row in raw:
            cert = str(row["CERT"])
            name = row["NAME"]
            assets = float(row.get("ASSET", 0.0))
            ticker, confidence = self.resolve_ticker(cert, name)
            flag = "" if ticker else "  <-- NO CONFIDENT TICKER MATCH, verify manually or drop"
            print(f"  CERT {cert:>8}  ${assets:>14,.0f}k  {name:<45} -> {ticker or '???':<6} "
                  f"(confidence={confidence:.2f}){flag}")
            resolved.append(ResolvedInstitution(
                cert=cert, fdic_name=name, total_assets_thousands=assets,
                ticker=ticker, match_confidence=confidence,
            ))
        return resolved


def _normalize_name(name: str) -> str:
    normalized = name.lower()
    for suffix in _SUFFIXES_TO_STRIP:
        normalized = normalized.replace(suffix, " ")
    return " ".join(normalized.split())


if __name__ == "__main__":
    # Offline smoke test: name normalization + fuzzy-match scoring only
    # (no network -- api.fdic.gov/sec.gov not reachable here).
    a = _normalize_name("JPMorgan Chase Bank, National Association")
    b = _normalize_name("JPMorgan Chase & Co.")
    score = SequenceMatcher(None, a, b).ratio()
    print(f"normalized: '{a}' vs '{b}' -> similarity={score:.2f}")
    assert score > 0.55, "expected JPMorgan bank-entity vs holding-company names to fuzzy-match reasonably well"

    unrelated = SequenceMatcher(None, a, _normalize_name("Wells Fargo Bank, National Association")).ratio()
    assert score > unrelated, "JPM should match its own holding company better than an unrelated bank's name"

    print("\ndata/universe_loader.py offline smoke test passed.")
    print("Live test (needs network access to api.fdic.gov and sec.gov), e.g.:")
    print('    provider = DynamicBankUniverseProvider()')
    print('    universe = provider.resolve_universe(n=20)')
