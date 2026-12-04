"""
data/news_headline_loader.py
==============================
Automated headline sourcing for the Alternative/NLP layer's FinBERT
sentiment signal. This is the piece that was actually FAKE in the
original pipeline, not just manual: `train.py`'s `build_alt_nlp_layer`
(before this change) fed FinBERT a single hand-written placeholder
sentence per ticker -- "{ticker} maintains stable financial position
amid market conditions" -- for EVERY day in the panel, even when
`--use-nlp` was explicitly passed. That is not "static data that needs
a manual step", it is a constant that produces the same near-zero
sentiment score for every institution on every day, which cannot
possibly carry any predictive signal. This module replaces it with
real, dynamically-fetched headlines.

Two providers, two different jobs
------------------------------------
  * `GoogleNewsRSSProvider` -- free, no API key, no signup. Uses
    Google News' public RSS search endpoint
    (https://news.google.com/rss/search?q=...), confirmed live this
    session. This is the right default for LIVE/production monitoring
    (see run_live_monitor.py): "what is the sentiment around Bank X
    RIGHT NOW" is exactly what an RSS search answers well. It is a
    WEAKER fit for reconstructing headlines from a specific past date
    range for backtesting (e.g. "what were the headlines about SVB in
    February 2023") -- Google's `before:`/`after:` search operators
    (undocumented for the RSS endpoint specifically, but widely
    observed to work since it shares Google's main search index) are
    used here as a best-effort date filter, not a guaranteed-complete
    historical archive. Treat results for dates more than a few weeks
    in the past as approximate coverage, not ground truth.
    NOTE on terms of use: Google News' terms restrict systematic
    scraping/redisplay of its content without permission -- fine for
    a research/personal pipeline like this one, but if you're building
    something that redistributes the fetched headlines (rather than
    just deriving a numeric sentiment score from them internally, the
    way this pipeline does), read https://policies.google.com/terms
    first and consider the licensed alternative below.

  * `TavilyNewsProvider` -- needs a `TAVILY_API_KEY` (free tier: 1,000
    searches/month, see .env.example), but gives OFFICIALLY documented
    `start_date`/`end_date` filtering (confirmed live this session
    against Tavily's API reference) via `topic="news"`, which makes it
    the more reliable choice for historical backtesting (svb_case_study
    .py) where you need "headlines specifically from this quarter of
    2022", not "headlines from roughly around then".

Both implement the same `NewsHeadlineProvider` interface so
`train.py`/`svb_case_study.py` can swap between them (or fall back
from Tavily to Google News if no API key is configured) without
touching any downstream code -- the same "swap the provider, not the
pipeline" pattern already established by data/data_loader.py's
`MarketDataProvider` interface.

Rate/cost reality check (read before a real run)
------------------------------------------------------
Fetching real headlines for EVERY ticker on EVERY trading day across a
multi-year panel is neither necessary nor practical (a 20-institution,
~12-year panel is ~60,000 (ticker, day) pairs). This module instead
fetches at a configurable stride (`fetch_every_n_days`, default 7 --
weekly) and FORWARD-FILLS the resulting sentiment score across the
days in between, exactly the same convention already used elsewhere in
this codebase for quarterly financials (real_data_loader.py) and
earnings-call extractions (svb_case_study.py) -- "the most recent
real reading persists until the next one updates it". This keeps the
number of API calls tractable (a 12-year panel becomes ~625 calls per
ticker instead of ~3000) while still letting sentiment shift on a
timescale a human news cycle actually operates on.

Verification status
------------------------
The Google News RSS URL format and the Tavily search request/response
shape were both confirmed via live web research this session. Neither
was executed end-to-end in this sandbox (bash_tool's network allowlist
doesn't include news.google.com or api.tavily.com). The RSS XML
parsing logic WAS offline-tested against a realistic mocked feed (see
this file's smoke test). Run `python -m data.news_headline_loader`
yourself on a machine with normal internet access before trusting this
for a real pipeline run.
"""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional

try:
    import requests
except ImportError as e:  # pragma: no cover
    raise ImportError("data/news_headline_loader.py needs `requests`: pip install requests") from e

from systemic_risk.data.cache import DiskCache

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


@dataclass
class Headline:
    ticker: str
    date: str          # "YYYY-MM-DD", best-effort (source-reported publish date)
    title: str
    source: str


class NewsHeadlineProvider:
    """Abstract interface every concrete headline source satisfies."""

    def fetch_headlines(self, company_query: str, as_of_date: str, window_days: int = 7) -> List[Headline]:
        """
        Returns headlines mentioning `company_query` published in the
        `window_days` immediately before (and including) `as_of_date`.
        """
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Free provider: Google News RSS
# --------------------------------------------------------------------------- #
class GoogleNewsRSSProvider(NewsHeadlineProvider):
    def __init__(self, session: Optional["requests.Session"] = None, cache_dir: str = "./data_cache",
                 max_headlines: int = 25):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; systemic-risk-gnn-research/1.0)"})
        self.cache = DiskCache(cache_dir=os.path.join(cache_dir, "http_cache"))
        self.max_headlines = max_headlines

    def fetch_headlines(self, company_query: str, as_of_date: str, window_days: int = 7) -> List[Headline]:
        end = datetime.strptime(as_of_date, "%Y-%m-%d")
        start = end - timedelta(days=window_days)
        # `before:`/`after:` are standard Google search operators;
        # widely observed (not officially documented for this specific
        # RSS endpoint) to work here since it rides on the same index
        # -- see module docstring caveat on historical reliability.
        query = f'{company_query} bank after:{start:%Y-%m-%d} before:{end:%Y-%m-%d}'
        cache_key = f"{query}"

        def _fetch():
            params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
            resp = self.session.get(GOOGLE_NEWS_RSS_URL, params=params, timeout=20)
            resp.raise_for_status()
            return resp.text

        try:
            xml_text = self.cache.get_or_fetch("google_news_rss", cache_key, _fetch, ttl_seconds=24 * 3600)
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: Google News RSS fetch failed for '{company_query}': {e}")
            return []

        return _parse_rss(xml_text, ticker=company_query)[: self.max_headlines]


# --------------------------------------------------------------------------- #
# Paid-tier-free provider: Tavily (better historical date control)
# --------------------------------------------------------------------------- #
class TavilyNewsProvider(NewsHeadlineProvider):
    def __init__(self, api_key: Optional[str] = None, cache_dir: str = "./data_cache", max_headlines: int = 25):
        self.api_key = api_key or os.environ.get("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError(
                "TavilyNewsProvider needs TAVILY_API_KEY set (env var or .env file). "
                "Get a free key (1,000 searches/month) at https://app.tavily.com -- "
                "or use GoogleNewsRSSProvider instead, which needs no key."
            )
        self.cache = DiskCache(cache_dir=os.path.join(cache_dir, "http_cache"))
        self.max_headlines = max_headlines

    def fetch_headlines(self, company_query: str, as_of_date: str, window_days: int = 7) -> List[Headline]:
        end = datetime.strptime(as_of_date, "%Y-%m-%d")
        start = end - timedelta(days=window_days)
        cache_key = f"{company_query}|{start:%Y-%m-%d}|{end:%Y-%m-%d}"

        def _fetch():
            payload = {
                "query": f"{company_query} bank news",
                "topic": "news",
                "search_depth": "basic",
                "start_date": f"{start:%Y-%m-%d}",
                "end_date": f"{end:%Y-%m-%d}",
                "max_results": self.max_headlines,
                "include_answer": False,
                "include_raw_content": False,
            }
            headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
            resp = requests.post(TAVILY_SEARCH_URL, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.json()

        try:
            payload = self.cache.get_or_fetch("tavily_news", cache_key, _fetch, ttl_seconds=24 * 3600)
        except Exception as e:  # noqa: BLE001
            print(f"    WARNING: Tavily news fetch failed for '{company_query}': {e}")
            return []

        results = payload.get("results", [])
        headlines = []
        for r in results[: self.max_headlines]:
            headlines.append(Headline(
                ticker=company_query,
                date=(r.get("published_date") or as_of_date)[:10],
                title=r.get("title", ""),
                source=r.get("url", "tavily"),
            ))
        return headlines


# --------------------------------------------------------------------------- #
# RSS parsing
# --------------------------------------------------------------------------- #
def _parse_rss(xml_text: str, ticker: str) -> List[Headline]:
    """
    Parses Google News' RSS <item> entries into Headline records.
    Uses the stdlib `xml.etree.ElementTree` (no extra dependency) --
    Google News RSS is well-formed, simple RSS 2.0, so this is
    sufficient without pulling in `feedparser` for a project that
    otherwise only needs `requests` as its new HTTP dependency.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    headlines = []
    for item in root.iter("item"):
        title_el = item.find("title")
        pubdate_el = item.find("pubDate")
        source_el = item.find("source")
        if title_el is None or not title_el.text:
            continue
        date_str = _parse_rss_date(pubdate_el.text) if pubdate_el is not None else None
        headlines.append(Headline(
            ticker=ticker,
            date=date_str or "",
            title=title_el.text.strip(),
            source=(source_el.text.strip() if source_el is not None and source_el.text else "google_news"),
        ))
    return headlines


def _parse_rss_date(raw: Optional[str]) -> Optional[str]:
    """RFC-822-ish pubDate (e.g. 'Mon, 10 Mar 2023 14:32:00 GMT') -> 'YYYY-MM-DD'."""
    if not raw:
        return None
    for fmt in ("%a, %d %b %Y %H:%M:%S %Z", "%a, %d %b %Y %H:%M:%S %z"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    match = re.search(r"(\d{1,2})\s+(\w{3})\s+(\d{4})", raw)
    if match:
        try:
            return datetime.strptime(" ".join(match.groups()), "%d %b %Y").strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- #
# Panel-level convenience wrapper: fetch at a stride, forward-fill the rest
# --------------------------------------------------------------------------- #
def build_headline_sentiment_series(
    provider: NewsHeadlineProvider,
    finbert_extractor,  # data.finbert_extractor.FinBERTSentimentExtractor, typed loosely to avoid a hard import cycle
    ticker: str,
    company_name: str,
    dates,  # pd.DatetimeIndex
    fetch_every_n_days: int = 7,
) -> "list[float]":
    """
    For one institution: fetches headlines at `fetch_every_n_days`
    stride across `dates`, scores each fetch with FinBERT, and
    forward-fills the resulting sentiment scalar across the days in
    between (same convention as the quarterly-financials forward-fill
    in real_data_loader.py). Returns a list[float] aligned 1:1 with
    `dates`, ready to drop into the alt-NLP feature layer's sentiment
    column.
    """
    n = len(dates)
    series = [0.0] * n
    last_score = 0.0
    for i in range(n):
        if i % fetch_every_n_days == 0:
            as_of = dates[i].strftime("%Y-%m-%d")
            headlines = provider.fetch_headlines(company_name, as_of, window_days=fetch_every_n_days)
            titles = [h.title for h in headlines]
            if titles:
                last_score = finbert_extractor.daily_aggregate(titles)
            print(f"      {ticker} {as_of}: {len(titles)} headlines fetched, "
                  f"sentiment={last_score:+.3f}")
        series[i] = last_score
    return series


if __name__ == "__main__":
    # Offline smoke test: RSS parsing logic only, against a mocked feed
    # (no network -- news.google.com is not reachable from this sandbox).
    mock_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Google News</title>
      <item>
        <title>Silicon Valley Bank shares slide on liquidity concerns</title>
        <pubDate>Fri, 08 Mar 2023 14:32:00 GMT</pubDate>
        <source>Reuters</source>
      </item>
      <item>
        <title>Regulators reportedly monitoring deposit outflows at regional lenders</title>
        <pubDate>Thu, 09 Mar 2023 09:10:00 GMT</pubDate>
        <source>Bloomberg</source>
      </item>
    </channel></rss>
    """
    parsed = _parse_rss(mock_rss, ticker="SIVB")
    assert len(parsed) == 2, f"expected 2 headlines, got {len(parsed)}"
    assert parsed[0].date == "2023-03-08"
    assert "liquidity concerns" in parsed[0].title
    print("Parsed headlines:")
    for h in parsed:
        print(f"  [{h.date}] ({h.source}) {h.title}")
    print("\ndata/news_headline_loader.py offline smoke test passed.")
    print("Live test (needs network access to news.google.com), e.g.:")
    print('    provider = GoogleNewsRSSProvider()')
    print('    print(provider.fetch_headlines("JPMorgan Chase", "2026-07-24", window_days=7))')
