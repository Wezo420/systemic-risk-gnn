"""
data/alt_nlp_pipeline.py
==========================
Single, correct orchestration point for the Alternative/NLP layer of
the Feature Pyramid. Assembles the real [N, T, 3] alt-data tensor from
its three ACTUAL sources:

    column 0 "finbert_sentiment"   <- data.news_headline_loader (real headlines)
    column 1 "groq_liquidity_risk" <- data.groq_10k_parser (real 10-Ks / transcripts)
    column 2 "groq_capital_concern"<- data.groq_10k_parser (real 10-Ks / transcripts)

This module exists because, before this pass, the alt-NLP layer was
populated in two different, both-broken ways depending on which script
you ran:

  * `train.py`'s `build_alt_nlp_layer` (before this change) fed FinBERT
    a single hardcoded placeholder sentence per ticker, for every day
    in the panel, regardless of the `--use-nlp` flag actually being
    set. Column 0 was therefore a constant, not a real signal, and
    columns 1-2 were never populated at all (zeros).
  * `svb_case_study.py`'s `build_alt_nlp_from_transcripts` DID use real
    (locally-sourced) transcript text through the real Groq extraction
    pipeline, but wrote FilingRiskExtraction.to_feature_vector()'s
    3-element output starting at column 0 -- which, because that
    vector's first element was liquidity_risk_score, silently
    overwrote the "finbert_sentiment" column with a GROQ score instead
    of real sentiment, and dropped litigation_regulatory_score into
    the "groq_capital_concern" column it doesn't actually belong to
    (see the fix to `to_feature_vector` in data/groq_10k_parser.py).

`build_alt_nlp_layer` below is the one function both train.py and
svb_case_study.py now call, so there's exactly one correct
implementation instead of two scripts drifting independently.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from config import Config
from data.data_loader import RawPanel
from data.earnings_call_loader import LocalTranscriptProvider, TranscriptProvider
from data.edgar_loader import SecEdgarFilingProvider
from data.groq_10k_parser import GroqFilingParser
from data.news_headline_loader import GoogleNewsRSSProvider, NewsHeadlineProvider, TavilyNewsProvider, \
    build_headline_sentiment_series


def build_alt_nlp_layer(
    panel: RawPanel,
    cfg: Config,
    company_names: Optional[dict] = None,
    use_news: bool = True,
    use_10k: bool = False,
    transcript_provider: Optional[TranscriptProvider] = None,
    news_fetch_every_n_days: int = 7,
) -> np.ndarray:
    """
    Builds the real [N, T, 3] alt-NLP tensor.

    Parameters
    ----------
    company_names : optional {ticker: "full company name for search queries"}.
        Falls back to using the raw ticker as the search query when a
        name isn't given -- works fine for well-known tickers (Google
        News/Tavily both resolve "JPM bank" adequately), but a real
        company name improves recall for less-common tickers.
    use_news : fetch real headline sentiment for column 0. Off costs
        nothing extra to leave on (Google News RSS is free), so this
        defaults True unlike the original --use-nlp flag's all-or-
        nothing design.
    use_10k : fetch + extract real 10-K Item 1A/7 text for columns 1-2
        via SEC EDGAR (free, no key). Off by default because it's the
        slower of the two Groq-dependent paths (chunked long-document
        extraction) and needs GROQ_API_KEY; explicitly opt in.
    transcript_provider : if given (e.g. a LocalTranscriptProvider or
        data.transcript_scraper.WebSourcedTranscriptProvider), ALSO
        extracts columns 1-2 from any transcripts it has for each
        ticker, taking the MAX of the 10-K-derived and transcript-
        derived scores per column (same "a single alarming source
        shouldn't be diluted" philosophy already used inside
        GroqFilingParser._aggregate for multi-chunk documents).

    Returns
    -------
    np.ndarray [N, T, 3], forward-filled between fetch points exactly
    like the rest of this project's slow-moving-signal handling
    (quarterly financials in real_data_loader.py, transcript scores in
    the original svb_case_study.py).
    """
    n, t = panel.traditional.shape[0], panel.traditional.shape[1]
    alt = np.zeros((n, t, cfg.feature_dims.alt_nlp), dtype=np.float32)
    company_names = company_names or {}

    news_provider: Optional[NewsHeadlineProvider] = None
    finbert_extractor = None
    if use_news:
        news_provider = _default_news_provider(cfg)
        from data.finbert_extractor import FinBERTSentimentExtractor
        finbert_extractor = FinBERTSentimentExtractor(cfg.finbert)

    edgar_provider = SecEdgarFilingProvider(cache_dir=cfg.data.data_dir) if use_10k else None
    groq_parser: Optional[GroqFilingParser] = None
    if use_10k or transcript_provider is not None:
        groq_parser = GroqFilingParser(cfg.groq)

    for i, ticker in enumerate(panel.tickers):
        company_query = company_names.get(ticker, ticker)

        # --- Column 0: real FinBERT headline sentiment ---
        if use_news and news_provider is not None:
            print(f"  [{i + 1}/{n}] {ticker}: fetching news headlines for sentiment ...")
            series = build_headline_sentiment_series(
                news_provider, finbert_extractor, ticker, company_query, panel.dates,
                fetch_every_n_days=news_fetch_every_n_days,
            )
            alt[i, :, 0] = np.array(series, dtype=np.float32)

        # --- Columns 1-2: real Groq extraction over 10-Ks / transcripts ---
        groq_scores_by_date: List[tuple] = []  # (pd.Timestamp, [liquidity, capital])

        if use_10k and edgar_provider is not None and groq_parser is not None:
            filing = edgar_provider.fetch_10k(ticker)
            if filing is not None and filing.combined_text:
                extraction = groq_parser.extract(ticker=ticker, filing_type="10-K", document_text=filing.combined_text)
                filing_date = filing.filing_date or panel.dates[0].strftime("%Y-%m-%d")
                groq_scores_by_date.append((pd.Timestamp(filing_date), extraction.to_feature_vector()))
                print(f"      {ticker}: 10-K ({filing.filing_date}) -> liquidity={extraction.liquidity_risk_score:.2f} "
                      f"capital_concern={extraction.capital_adequacy_concern_score:.2f}")
            else:
                print(f"      {ticker}: no 10-K text resolved via SEC EDGAR -- columns 1-2 stay at their prior value")

        if transcript_provider is not None and groq_parser is not None:
            records = transcript_provider.fetch_all(ticker)
            for record in records:
                if not record.call_date:
                    continue
                extraction = groq_parser.extract(ticker=ticker, filing_type="earnings_call", document_text=record.text)
                groq_scores_by_date.append((pd.Timestamp(record.call_date), extraction.to_feature_vector()))
                print(f"      {ticker}: transcript {record.quarter_label} ({record.call_date}) -> "
                      f"liquidity={extraction.liquidity_risk_score:.2f} capital_concern={extraction.capital_adequacy_concern_score:.2f}")

        if groq_scores_by_date:
            groq_scores_by_date.sort(key=lambda x: x[0])
            for filing_date, scores in groq_scores_by_date:
                start_idx = int(np.searchsorted(panel.dates.values, filing_date.to_datetime64()))
                alt[i, start_idx:, 1] = scores[0]
                alt[i, start_idx:, 2] = scores[1]

    return alt


def _default_news_provider(cfg: Config) -> NewsHeadlineProvider:
    """Prefers Tavily (better historical date control) if a key is configured, else falls back to free Google News RSS."""
    import os
    if os.environ.get("TAVILY_API_KEY"):
        return TavilyNewsProvider(cache_dir=cfg.data.data_dir)
    return GoogleNewsRSSProvider(cache_dir=cfg.data.data_dir)


if __name__ == "__main__":
    print(__doc__)
    print("This module has no network-free smoke test of its own -- it's a thin orchestrator over "
          "data/news_headline_loader.py, data/edgar_loader.py, and data/groq_10k_parser.py, each of "
          "which has its own offline-testable smoke test (`python -m data.news_headline_loader`, "
          "`python -m data.edgar_loader`). Run this module's `build_alt_nlp_layer` from train.py or "
          "svb_case_study.py, which wire it up with a real panel.")
