"""
data/earnings_call_loader.py
=============================
Sourcing layer for earnings-call TRANSCRIPT TEXT. This is deliberately
separate from the extraction logic (which already exists and works
unchanged -- see below): the hard part of this pillar was never "can
Groq read an earnings call transcript and extract risk signals", it's
"where do you legally and freely get the transcript text in the first
place".

What I found when I actually checked (this session, live)
--------------------------------------------------------------
There is no free, bulk, no-signup earnings-call transcript API. Every
option is one of:
  * Paid from the first call (LSEG/Refinitiv, AlphaSense, FactSet).
  * Free to sign up for an API key, but transcripts specifically gated
    behind a paid add-on tier (Finnhub, Financial Modeling Prep).
  * Free to read ONE AT A TIME in a browser, paid only for
    programmatic/bulk access (e.g. earningscalls.dev).
None of these are "point a script at it and download 20 years of
transcripts for free," which is what would have been needed to treat
this the same way as the FDIC/FRED/stooq pillars in real_data_loader.py.

Given that, and that the actual use case here (the SVB case study,
~4-6 institutions x a handful of quarters) needs on the order of 20-30
transcripts, NOT tens of thousands, the right-sized solution is manual
sourcing: read each transcript for free in a browser (company investor-
relations pages post them directly, and sites like earningscalls.dev
let you read any single one at no cost), save the text to a local file,
and let this module pick it up. That is what `LocalTranscriptProvider`
below does. `APITranscriptProvider` is included as a documented,
ready-to-wire stub for if you later get a paid subscription and want
to scale past manual sourcing -- it is NOT tested against a real key
and its exact request format should be verified against that
provider's current docs before use.

The extraction step needs NO new code
----------------------------------------
`data.groq_10k_parser.GroqFilingParser.extract(ticker, filing_type,
document_text)` already takes an arbitrary `filing_type` string and
arbitrary `document_text` -- it was never actually 10-K-specific. Once
you have transcript text (from either provider below), you extract
risk signals from it exactly the same way as a 10-K:

    parser.extract(ticker="SIVB", filing_type="earnings_call", document_text=transcript_text)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from systemic_risk.extras.config import GroqConfig
from systemic_risk.extras.groq_10k_parser import GroqFilingParser, FilingRiskExtraction


@dataclass
class TranscriptRecord:
    ticker: str
    quarter_label: str   # e.g. "Q4-2022"
    call_date: str          # "YYYY-MM-DD"
    text: str
    source: str               # where this text came from, for provenance/citation


class TranscriptProvider:
    """Abstract interface every concrete transcript source satisfies."""

    def fetch(self, ticker: str, quarter_label: str) -> Optional[TranscriptRecord]:
        raise NotImplementedError

    def fetch_all(self, ticker: str) -> List[TranscriptRecord]:
        raise NotImplementedError


class LocalTranscriptProvider(TranscriptProvider):
    """
    Reads transcript text from local files you've sourced by hand (free
    to do -- copy the text from your company's investor-relations
    "events & presentations" page, or read it for free at a site like
    earningscalls.dev and paste it into a file). This is the provider
    the SVB case study is meant to use.

    Directory convention: `{transcripts_dir}/{TICKER}/{quarter_label}.txt`
    e.g. `data_cache/transcripts/SIVB/Q4-2022.txt`. Plain text, no
    special formatting required -- GroqFilingParser chunks and parses
    whatever's in the file.
    """

    def __init__(self, transcripts_dir: str = "./data_cache/transcripts"):
        self.transcripts_dir = Path(transcripts_dir)

    def fetch(self, ticker: str, quarter_label: str) -> Optional[TranscriptRecord]:
        path = self.transcripts_dir / ticker / f"{quarter_label}.txt"
        if not path.exists():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        call_date = self._infer_date_from_metadata(path) or ""
        return TranscriptRecord(ticker=ticker, quarter_label=quarter_label, call_date=call_date,
                                 text=text, source=str(path))

    def fetch_all(self, ticker: str) -> List[TranscriptRecord]:
        ticker_dir = self.transcripts_dir / ticker
        if not ticker_dir.exists():
            return []
        records = []
        for path in sorted(ticker_dir.glob("*.txt")):
            quarter_label = path.stem
            record = self.fetch(ticker, quarter_label)
            if record is not None:
                records.append(record)
        return records

    @staticmethod
    def _infer_date_from_metadata(path: Path) -> Optional[str]:
        """
        Optional convention: a sidecar `{quarter_label}.meta` file with
        a single line `call_date: YYYY-MM-DD`, if you want to record the
        exact call date rather than relying on the quarter label alone
        (useful since the alignment logic elsewhere in this project
        forward-fills a filing's signal from its actual date, not the
        quarter label).
        """
        meta_path = path.with_suffix(".meta")
        if not meta_path.exists():
            return None
        for line in meta_path.read_text().splitlines():
            if line.strip().startswith("call_date:"):
                return line.split(":", 1)[1].strip()
        return None

    def list_missing(self, tickers: List[str], quarter_labels: List[str]) -> List[str]:
        """
        Convenience check before a real run: which (ticker, quarter)
        transcript files you still need to go source by hand. Print
        this at the start of a case-study script so it's obvious what
        manual work remains rather than discovering it mid-run.
        """
        missing = []
        for ticker in tickers:
            for q in quarter_labels:
                if not (self.transcripts_dir / ticker / f"{q}.txt").exists():
                    missing.append(f"{ticker}/{q}")
        return missing


class APITranscriptProvider(TranscriptProvider):
    """
    STUB for a paid transcript API (Financial Modeling Prep, Finnhub,
    API Ninjas, or similar). NOT tested against a real key or a live
    response in this session -- verify the exact endpoint path, auth
    header, and JSON field names against your provider's CURRENT docs
    before relying on this; transcript-API vendors change their schemas
    more often than the government data sources in real_data_loader.py.
    This class only exists so switching from manual to paid sourcing
    later is a matter of filling in `_call_api`, not a rewrite.
    """

    def __init__(self, api_key: str, base_url: str):
        if not api_key:
            raise ValueError("APITranscriptProvider needs an api_key from whichever provider you choose.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def fetch(self, ticker: str, quarter_label: str) -> Optional[TranscriptRecord]:
        raise NotImplementedError(
            "Fill this in against your chosen provider's current API docs -- the request shape "
            "(query params vs. path params, auth header name, response JSON structure) varies by "
            "vendor and was not verified against a live key in this session."
        )

    def fetch_all(self, ticker: str) -> List[TranscriptRecord]:
        raise NotImplementedError("See fetch().")


def extract_risk_from_transcripts(
    provider: TranscriptProvider, ticker: str, groq_cfg: GroqConfig
) -> List[FilingRiskExtraction]:
    """
    Convenience wrapper: pulls every transcript this provider has for
    `ticker` and runs the EXISTING, unmodified GroqFilingParser over
    each one with filing_type="earnings_call". This is the function
    svb_case_study.py (or a future extension of it) would call once
    transcripts are actually sourced.
    """
    parser = GroqFilingParser(groq_cfg)
    records = provider.fetch_all(ticker)
    results = []
    for record in records:
        extraction = parser.extract(ticker=ticker, filing_type="earnings_call", document_text=record.text)
        results.append(extraction)
    return results


if __name__ == "__main__":
    # Smoke test using LocalTranscriptProvider against a hand-written
    # sample file -- no network, no API key, fully runnable offline.
    provider = LocalTranscriptProvider(transcripts_dir="./_smoke_test_transcripts")
    sample_dir = Path("./_smoke_test_transcripts/DEMO")
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "Q4-2022.txt").write_text(
        "Operator: Welcome to the DEMO Bank fourth quarter earnings call.\n"
        "CFO: Thank you. Our net interest margin compressed this quarter as deposit costs "
        "rose faster than asset yields. We remain confident in our liquidity position, "
        "though we are monitoring deposit concentration among our largest commercial clients "
        "closely given current market conditions.\n"
    )
    missing = provider.list_missing(["DEMO"], ["Q4-2022", "Q1-2023"])
    print("Missing transcripts:", missing)  # expect ["DEMO/Q1-2023"]
    record = provider.fetch("DEMO", "Q4-2022")
    print(f"Fetched transcript: {len(record.text)} chars from {record.source}")
    print("(Run extract_risk_from_transcripts(...) with a real GROQ_API_KEY to see the extraction step.)")
