# Dynamic Graph Neural Networks for Systemic Risk & Financial Contagion Modeling

Predicts bank-level financial distress 7 to 10 trading days in advance by modeling
contagion pathways across a banking network with a hybrid Graph Attention Network
(spatial) + Gated Recurrent Unit (temporal) architecture, enriched with an LLM-driven
alternative data layer and Monte Carlo Dropout uncertainty quantification, and
benchmarked against a real CAMELS-style regulatory baseline.

## Architecture

```
                         FEATURE PYRAMID (per bank, per day)
   ┌─────────────────────────────────────────────────────────────────┐
   │ Traditional : CET1 ratio, leverage ratio, LCR, NSFR, ROA, NPL   │
   │ Market      : CDS spread, implied vol, credit spread, returns   │
   │ Macro       : VIX, yield curve, TED spread, credit-to-GDP gap   │
   │ Alt / NLP   : FinBERT headline sentiment, Groq 10-K risk scores │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ CAUSAL EDGE DISCOVERY (utils/causal_discovery.py)               │
   │   Rolling-window pairwise Granger causality on CDS spreads      │
   │   -> directed, stability-filtered causal skeleton (edge_index)  │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ SPATIAL BRAIN: Graph Attention Network (models/gat_gru.py)      │
   │   Learns per-neighbor, per-timestep contagion transmission      │
   │   strength (attention weight) over the causal skeleton          │
   └─────────────────────────────────────────────────────────────────┘
                                    │  (repeated once per day in window)
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ TEMPORAL BRAIN: GRU risk memory (models/gat_gru.py)             │
   │   Shared GRUCell tracks each node's accumulated risk trajectory │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ MONTE CARLO DROPOUT (models/gat_gru.py)                         │
   │   N stochastic forward passes -> mean risk probability + CI     │
   │   + utils/attention_monitor.py: attention-concentration shift   │
   │     detection alongside the probability signal                  │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ XAI MODULE: Groq / Llama-family (models/groq_xai_agent.py)      │
   │   Top-attention subgraph + probabilistic output -> natural      │
   │   language "Intelligence Brief" for a supervisory audience      │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ BENCHMARK: CAMELS-style baseline (models/camels_baseline.py)    │
   │   Traditional-ratios-only trigger, calibrated the same          │
   │   anti-lookahead way -- what the GNN's lead time is measured    │
   │   against, not an assumed advantage                             │
   └─────────────────────────────────────────────────────────────────┘
```

## What changed in this pass: static data → dynamic data

The original version of this project had a real, well-documented gap: several
pieces of the "4-pillar feature pipeline" were either fully manual (earnings-call
transcripts had to be hand-copied from a browser) or, in one case, not real at all
(`train.py --use-nlp` fed FinBERT a single hardcoded placeholder sentence per
ticker, and nothing in the repo ever fetched a real 10-K). There was also no
CAMELS baseline anywhere in the code, so "an early warning advantage over CAMELS"
had nothing to actually be an advantage *over*, and `svb_case_study.py`'s own
docstring promised attention-weight-shift detection that the code never
implemented. This pass closes those gaps with real, live data sourcing and fixes
a couple of real correctness bugs found along the way (see `CHANGES.md` for the
full list with rationale).

| Pillar / capability                  | Before                                   | Now                                                                 |
|---------------------------------------|-------------------------------------------|------------------------------------------------------------------------|
| Bank failure labels, financials, prices, macro | Already dynamic (FDIC/FRED/stooq, live) | Unchanged -- already good                                          |
| Credit-to-GDP gap                     | Hardcoded zero (documented TODO)           | Live BIS bulk CSV (`data/real_data_loader.py`)                      |
| Headline sentiment (FinBERT)          | **Fake** -- one hardcoded placeholder sentence per ticker | Real headlines via Google News RSS (free) or Tavily (`data/news_headline_loader.py`) |
| 10-K filing text                      | **Missing entirely** -- extraction engine existed, nothing fed it | Automated SEC EDGAR fetch + Item 1A/7 extraction (`data/edgar_loader.py`) |
| Earnings-call transcripts             | 100% manual copy-paste into local files    | Automated Tavily search + Playwright fallback scraping (`data/transcript_scraper.py`), still falls back to manual sourcing if nothing free is found |
| Bank universe                         | Hardcoded 20-ticker list in `config.py`    | Optionally resolved live from FDIC BankFind + SEC ticker mapping (`data/universe_loader.py`) |
| Groq model selection                  | Hardcoded string, silently rots as Groq deprecates models | Resolved against Groq's live `/models` catalog at runtime (`utils/model_catalog.py`) |
| CAMELS baseline                       | Did not exist                              | `models/camels_baseline.py` -- traditional-ratios-only trigger + lead-time/AUROC comparison |
| Attention-weight-shift detection      | Promised in a docstring, not implemented   | `utils/attention_monitor.py` -- calibrated concentration/entropy shift detector |
| Control-bank CERT resolution (SVB case study) | Comment claimed dynamic lookup; code was hardcoded, contradicting it | Genuinely dynamic (`RealBankDataProvider.lookup_cert_by_name`), hardcoded values kept only as a clearly-labeled offline fallback |

## Directory structure

```
systemic_risk_gnn/
├── config.py                     # all hyperparameters, as typed dataclasses
├── requirements.txt
├── .env.example                  # copy to .env -- GROQ_API_KEY, TAVILY_API_KEY (optional), SEC contact info
├── data/
│   ├── data_loader.py              # traditional/market/macro layers (synthetic provider included)
│   ├── real_data_loader.py          # REAL provider: FDIC failures/financials, FRED macro, BIS credit gap, stooq prices
│   ├── edgar_loader.py              # NEW: automated SEC EDGAR 10-K fetch + Item 1A/7 extraction
│   ├── news_headline_loader.py      # NEW: automated news headlines (Google News RSS / Tavily) for FinBERT
│   ├── transcript_scraper.py        # NEW: automated earnings-call transcript sourcing (Tavily + Playwright)
│   ├── universe_loader.py           # NEW: dynamic bank universe (FDIC BankFind + SEC ticker resolution)
│   ├── alt_nlp_pipeline.py          # NEW: single correct orchestrator for the real alt-NLP layer
│   ├── earnings_call_loader.py      # local-file transcript provider (now one option among several)
│   ├── finbert_extractor.py        # FinBERT headline sentiment (Alt-data layer)
│   ├── groq_10k_parser.py          # Groq IE over 10-Ks & earnings calls
│   └── feature_pyramid.py          # assembles + normalizes all 4 layers, windows sequences
├── models/
│   ├── gat_gru.py                  # GAT (spatial) + GRU (temporal) + MC Dropout
│   ├── groq_xai_agent.py           # Groq-powered Intelligence Brief generator
│   └── camels_baseline.py          # NEW: CAMELS-style traditional-ratio baseline + lead-time comparison
├── utils/
│   ├── causal_discovery.py         # Granger causality -> static or dynamic (per-window) causal skeleton
│   ├── graph_utils.py              # numpy/PyG bridging, attention-subgraph extraction
│   ├── attention_monitor.py        # NEW: attention-weight-shift anomaly detection
│   ├── model_catalog.py            # NEW: live Groq model-ID resolution
│   └── cache.py                    # NEW: shared disk cache for every new data-sourcing module
├── train.py                        # end-to-end training + evaluation entry point (synthetic data)
├── svb_case_study.py               # retrospective validation on the real March 2023 crisis
└── CHANGES.md                      # full list of changes in this pass, with rationale for each
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
playwright install chromium         # only needed for data/transcript_scraper.py's JS-rendering fallback
cp .env.example .env                # then edit .env -- see below for what's required vs. optional
```

- `GROQ_API_KEY` -- required for `data/groq_10k_parser.py`, `models/groq_xai_agent.py`, and any
  `--use-nlp --use-10k` / `--use-transcripts` run.
- `TAVILY_API_KEY` -- optional (free tier, 1,000 searches/month). Improves historical headline
  date-filtering and enables automated transcript sourcing. Everything still runs without it --
  headline sentiment falls back to the free, no-key Google News RSS provider, and transcript
  auto-sourcing is simply skipped with a printed note.
- `SEC_EDGAR_APP_NAME` / `SEC_EDGAR_CONTACT_EMAIL` -- optional but recommended (SEC's fair-access
  policy asks for a descriptive User-Agent; not enforced today but a generic default is more likely
  to eventually get rate-limited).
- The core GNN pipeline (causal discovery, GAT+GRU training, Monte Carlo Dropout, the CAMELS
  baseline) runs fully offline against the built-in synthetic data provider without any API key or
  network access at all.

## Running

```bash
# Single chronological split: fast, good for iterating on architecture/hyperparameters
python train.py --epochs 100

# Walk-forward cross-validation -- the number that's actually defensible to report anywhere
python train.py --walk-forward --epochs 100 --device cuda

# With the REAL alt-NLP layer (real headlines; add --use-10k for real SEC filings too)
python train.py --walk-forward --epochs 100 --use-nlp --use-10k --device cuda

# Dynamic per-window causal graphs (combines with any of the above)
python train.py --dynamic-graph --walk-forward --epochs 100 --device cuda
```

Each module is independently runnable as an OFFLINE smoke test (no network needed), e.g.
`python -m models.gat_gru`, `python -m utils.causal_discovery`, `python -m models.camels_baseline`,
`python -m utils.attention_monitor`, `python -m data.edgar_loader`, `python -m data.news_headline_loader`,
`python -m data.transcript_scraper`, `python -m data.universe_loader`, `python -m utils.model_catalog`.
These validate parsing/extraction/statistical logic against realistic mocked data without touching
the network -- they are NOT a substitute for running the real thing once you have network access;
see "Verification status" in each new module's docstring for exactly what was and wasn't tested live.

## Real data: the SVB case study, and validating the resume claims

`svb_case_study.py` is the script that makes each headline claim checkable rather than asserted:

```bash
python -m data.real_data_loader                     # smoke test against SVB alone, run this first
python svb_case_study.py --epochs 100 --device cuda  # baseline: traditional+market+macro only, no NLP

# Full pipeline: real headlines, real 10-Ks, auto-scraped transcripts, CAMELS comparison,
# attention-shift detection -- everything this project claims, run together
python svb_case_study.py --epochs 100 --device cuda \
    --use-nlp --use-10k --use-transcripts --scrape-transcripts
```

| Resume bullet | What actually computes it |
|---|---|
| "Hybrid GAT+GRU spatiotemporal GNN" | `models/gat_gru.py` -- unchanged, already solid |
| "92% AUC-ROC on crisis detection benchmarks" | `train.py --walk-forward`'s aggregated OOS AUROC (synthetic data by default) **or**, for a real-data number, `svb_case_study.py`'s pooled eval-window AUROC printed alongside the CAMELS baseline's. Report whatever a real run actually produces -- there is no pre-baked 92% anywhere in this code, and by default `train.py` runs on synthetic data, which should not be cited as a real-world result (see "General note" below). |
| "7 to 10 day early warning advantage over CAMELS" | `models/camels_baseline.py`'s `compare_lead_time()`, called from `svb_case_study.py`'s final "GNN vs. CAMELS-style baseline" section. This used to have no baseline to compare against at all. |
| "4-pillar feature pipeline ... constrained by Granger Causality" | `data/feature_pyramid.py` + `utils/causal_discovery.py` (unchanged, already solid) fed by real sources: `data/real_data_loader.py` (traditional/market/macro) and `data/alt_nlp_pipeline.py` (real FinBERT sentiment + real Groq 10-K/transcript extraction, replacing the old fake placeholder) |
| "Detecting SVB's risk trajectory ... via anomalous attention weight shifts" | `utils/attention_monitor.py`, called from `svb_case_study.py`'s day-by-day eval loop. This used to be promised in a docstring with no implementation. |
| "... and Monte Carlo Dropout predictive distributions" | `models/gat_gru.py`'s `MCDropoutPredictor` -- unchanged, already solid |

Every one of these prints its actual result, including negative/null results (a model that never
crosses threshold, an advantage that's undefined, a shift that's never detected) -- report whatever
a real run produces, not a pre-chosen number.

`data/real_data_loader.py` implements the same `MarketDataProvider` interface as
the synthetic generator, sourced from real, free, no-API-key data:
- **Bank failure labels**: FDIC's public failed-bank list -- e.g. Silicon Valley Bank
  (CERT 24735, closed 2023-03-10), Signature Bank (CERT 57053, 2023-03-12), First Republic Bank
  (CERT 59017, 2023-05-01).
- **Traditional layer**: FDIC BankFind Suite financials API, substituting confirmed fields
  (ASSET, DEP, NETINC, ROA, ROE, EQ) for the synthetic schema's Basel-III-named columns -- see the
  module docstring before citing results that assume literal CET1/LCR/NSFR numbers.
- **Macro layer**: FRED (VIX, 10y-2y yield spread, a high-yield credit spread substituting for the
  discontinued TED spread) + **BIS's official credit-to-GDP gap** (new in this pass; free quarterly
  bulk CSV, forward-filled onto the daily grid -- verify the auto-detected column names against a
  real download before trusting it, see `_fetch_bis_credit_gap`'s docstring).
- **Market layer**: stooq.com daily prices, with realized volatility standing in for options-implied
  vol/CDS spreads (still no free source found for those -- see below).

Control-bank CERTs (JPM, BAC, WFC, USB) are resolved by NAME at runtime via
`RealBankDataProvider.lookup_cert_by_name`, with a clearly-labeled hardcoded fallback used only if
the live lookup fails -- print and sanity-check the printed matches before trusting a run.

## Automated 10-K sourcing (`data/edgar_loader.py`)

Fully free, no API key: `company_tickers.json` for ticker→CIK, the `data.sec.gov/submissions` API
for each company's filing history, then a direct fetch of the 10-K's primary document with
Item 1A (Risk Factors) / Item 7 (MD&A) extracted via a boundary-anchored regex over SEC's standard
item-heading conventions -- these are the two sections that actually carry forward-looking risk
language, matching what `GroqConfig.max_chars_per_chunk`'s design already assumed ("we chunk and
only send the sections that matter"). SEC asks callers to self-identify via User-Agent and to stay
under a modest request rate; both are handled automatically (see `.env.example`).

## Automated headline sourcing (`data/news_headline_loader.py`)

Two providers behind one interface: `GoogleNewsRSSProvider` (free, no key, good for live/current
sentiment) and `TavilyNewsProvider` (needs `TAVILY_API_KEY`, but has officially documented
`start_date`/`end_date` filtering, which matters more for historical backtesting than for live
monitoring). Fetches at a configurable stride (default weekly) and forward-fills between fetches --
the same convention already used elsewhere in this project for other slow-moving signals -- to keep
API call volume tractable across a multi-year panel. Read the module docstring's note on Google
News' terms of use before redistributing (rather than just internally deriving a sentiment score
from) fetched headlines.

## Automated transcript sourcing (`data/transcript_scraper.py`)

Tavily search (`include_raw_content=True`) first, since it returns already-extracted page text for
many results directly; a headless-Chromium Playwright fallback for JS-heavy pages Tavily's
extractor couldn't fully render. Writes to the exact same `{transcripts_dir}/{TICKER}/{quarter}.txt`
convention `LocalTranscriptProvider` already reads, so this is additive -- run it once to
auto-populate the directory, or use `WebSourcedTranscriptProvider` directly for fetch-on-demand.
This does not invent a bulk transcript archive that doesn't exist (there still isn't one, free or
otherwise) -- it automates the same web research a human would do by hand, and `list_missing()`
still tells you which (ticker, quarter) pairs it couldn't find anything for.

## Dynamic bank universe (`data/universe_loader.py`)

Pulls the current largest FDIC-insured institutions by assets and resolves each to a public ticker
via fuzzy matching against SEC's ticker→name map, with a small hand-verified override table for
money-center banks whose FDIC legal-entity name doesn't fuzzy-match its holding company's public
name well. Every match is printed with a confidence score for manual sanity-checking -- automated
institution matching should always be spot-checked before a real run, same principle already
established by `lookup_cert_by_name`.

## Earnings-call transcripts: when automated sourcing comes up empty

There is still no free, bulk, no-signup earnings-call transcript API (this was true before this
pass and remains true -- Finnhub/FMP gate transcripts behind paid tiers; sites that host them free
only support reading one at a time). `data/transcript_scraper.py` automates the same web research a
human would otherwise do by hand; for any (ticker, quarter) it can't find free coverage for,
`LocalTranscriptProvider`'s manual-file convention (`data_cache/transcripts/{TICKER}/{quarter}.txt`)
is still there as a fallback. `APITranscriptProvider` remains a documented, unverified stub for a
paid transcript-API subscription if you need guaranteed complete coverage.

## General note on all "real data" claims above

For anything sourced from `data/data_loader.py`'s `SyntheticMarketDataProvider` (the default
`train.py` path): it generates a physically-plausible panel so the whole pipeline is runnable
end-to-end without any data license -- but it is **not** real market data, and no metric produced
against it should be cited as a real-world result. Use `svb_case_study.py` for anything you intend
to cite externally.

## What's still not fully solved (read before a real run)

- **CDS spreads / options-implied volatility**: still no free source found anywhere in this pass
  either -- these remain Bloomberg/Markit/OPRA-licensed data in practice. Realized volatility
  (rolling return std) stands in for implied vol; the CDS-spread column stays at zero, visibly, in
  `real_data_loader.py`.
- **BIS credit-to-GDP gap column names**: the download URL was confirmed live; the exact CSV column
  names inside it were not (this sandbox can't unzip/inspect the file -- see `_fetch_bis_credit_gap`'s
  docstring). The code detects plausible column names defensively and prints a clear warning if it
  can't; verify against a real download.
- **Sandbox network restrictions**: every new network-calling module in this pass (`edgar_loader.py`,
  `news_headline_loader.py`, `transcript_scraper.py`, `universe_loader.py`, `model_catalog.py`, the
  BIS fetch in `real_data_loader.py`) was verified via live web research for its URLs/response shapes,
  and offline-tested against realistic mocked data, but NOT executed end-to-end against the real
  internet -- this sandbox's bash tool can only reach package registries (pypi/npm/github), not
  sec.gov, news.google.com, api.tavily.com, banks.data.fdic.gov, or api.groq.com. Run
  `python -m <module>` yourself on a machine with normal internet access before trusting any of this
  for a real pipeline run -- each module's docstring says exactly this under "Verification status."
- **Google News RSS terms of use**: fine for internally deriving a sentiment score (what this
  pipeline does), read `policies.google.com/terms` first if you plan to redisplay fetched headlines.
- **Transcript coverage**: automated sourcing finds whatever free coverage happens to exist; it is
  not a guaranteed-complete historical archive. Some (ticker, quarter) pairs, especially smaller
  regional banks or older quarters, may simply have nothing findable for free.

## Design notes / financial intuition

Every non-trivial modeling choice is explained inline in the source as a docstring or comment at the
point it's made, including why Granger causality (not correlation) defines the graph edges, why GAT
attention is a reasonable proxy for contagion transmission strength, why the GRU is node-weight-shared,
why Monte Carlo Dropout's interval width is itself a risk signal, why the LLM layers are split by
document length/frequency, why the CAMELS baseline is deliberately restricted to traditional-layer
ratios only (so the GNN's advantage comes from its architecture, not from an unfair comparison), and
why attention-shift detection requires both max-weight and entropy to move together before flagging.
