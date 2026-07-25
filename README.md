# Dynamic Graph Neural Networks for Systemic Risk & Financial Contagion Modeling

Predicts bank-level financial distress 7 to 10 trading days in advance by modeling
contagion pathways across a banking network with a hybrid Graph Attention Network
(spatial) + Gated Recurrent Unit (temporal) architecture, enriched with an LLM-driven
alternative data layer and Monte Carlo Dropout uncertainty quantification.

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
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ XAI MODULE: Groq / Llama-3 70B (models/groq_xai_agent.py)       │
   │   Top-attention subgraph + probabilistic output -> natural      │
   │   language "Intelligence Brief" for a supervisory audience      │
   └─────────────────────────────────────────────────────────────────┘
```

## Directory structure

```
systemic_risk_gnn/
├── config.py                    # all hyperparameters, as typed dataclasses
├── requirements.txt
├── .env.example                 # copy to .env and fill in GROQ_API_KEY
├── data/
│   ├── data_loader.py             # traditional/market/macro layers (synthetic provider included)
│   ├── real_data_loader.py         # REAL provider: FDIC failures/financials, FRED macro, stooq prices
│   ├── earnings_call_loader.py     # earnings-call transcript sourcing (local files; no free bulk API exists)
│   ├── finbert_extractor.py       # FinBERT headline sentiment (Alt-data layer)
│   ├── groq_10k_parser.py         # Groq IE over 10-Ks & earnings calls
│   └── feature_pyramid.py         # assembles + normalizes all 4 layers, windows sequences
├── models/
│   ├── gat_gru.py                 # GAT (spatial) + GRU (temporal) + MC Dropout
│   └── groq_xai_agent.py          # Groq-powered Intelligence Brief generator
├── utils/
│   ├── causal_discovery.py         # Granger causality -> static or dynamic (per-window) causal skeleton
│   └── graph_utils.py               # numpy/PyG bridging, attention-subgraph extraction
├── train.py                        # end-to-end training + evaluation entry point (synthetic data)
└── svb_case_study.py                # retrospective validation on the real March 2023 crisis
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then edit .env and set GROQ_API_KEY=your_key_here
```

`GROQ_API_KEY` is only required for the two Groq-powered modules
(`data/groq_10k_parser.py`, `models/groq_xai_agent.py`) and for `train.py --use-nlp`.
The core GNN pipeline (causal discovery, GAT+GRU training, Monte Carlo Dropout) runs
fully offline against the built-in synthetic data provider without any API key.
`data/real_data_loader.py` needs internet access to fdic.gov, stlouisfed.org, and
stooq.com — none of these need a key either.

## Running

```bash
# Single chronological split: fast, good for iterating on architecture/hyperparameters
python train.py --epochs 100

# Walk-forward cross-validation: slower (retrains per fold), but this is the
# aggregated out-of-sample AUROC/AUPRC that's actually defensible to report
# anywhere, since a single split's score on a rare, clustered event label can
# be an artifact of which period you happened to land on.
python train.py --walk-forward --epochs 100 --device cuda

# Dynamic per-window causal graphs: recomputes the causal skeleton periodically
# from trailing history instead of one static graph for the whole run. Combines
# with --walk-forward. Slower (recomputes Granger causality many times).
python train.py --dynamic-graph --walk-forward --epochs 100 --device cuda
```

Number of folds, panel length, and the distress-label calibration window are
all set in `config.py` (`DataConfig.n_cv_folds`, `min_total_days`,
`distress_calibration_days`, `distress_quantile`).

This will:
1. Generate (or load a cached) synthetic multi-bank panel.
2. Run Granger causality discovery to build the causal skeleton.
3. Train the GAT+GRU model with early stopping on validation AUPRC.
4. Evaluate on a held-out, chronologically-split test set.
5. Run Monte Carlo Dropout on the most recent test snapshot and print a
   sample probabilistic risk report.

Each module is also independently runnable as a smoke test, e.g.
`python -m models.gat_gru`, `python -m utils.causal_discovery`,
`python -m data.feature_pyramid`.

## Generating an Intelligence Brief

After training, combine the MC Dropout output and the GAT's top-attention neighbors
(see `utils/graph_utils.top_attention_subgraph`) into an `IntelligenceBriefInput` and
pass it to `GroqXAIAgent.generate_brief` (see the `__main__` block in
`models/groq_xai_agent.py` for a complete worked example).

## Real data: the SVB case study

`data/real_data_loader.py` implements the same `MarketDataProvider` interface as
the synthetic generator, sourced from real, free, no-API-key data:
- **Bank failure labels**: FDIC's public failed-bank list. Real closing dates,
  not a synthetic threshold — e.g. Silicon Valley Bank (CERT 24735, closed
  2023-03-10), Signature Bank (CERT 57053, 2023-03-12), First Republic Bank
  (CERT 59017, 2023-05-01).
- **Traditional layer**: FDIC BankFind Suite financials API (ASSET, DEP, NETINC,
  ROA, ROE, EQ — quarterly, forward-filled daily). Note: this substitutes ratios
  computed from those confirmed fields for the synthetic schema's Basel-III-named
  columns (CET1/LCR/NSFR/NPL), since exact free-data equivalents for those
  specific fields weren't confirmed — see the module docstring before citing
  results that assume literal CET1/LCR/NSFR numbers.
- **Macro layer**: FRED (VIX, 10y-2y yield spread, a high-yield credit spread
  substituting for the now-discontinued TED spread).
- **Market layer**: stooq.com daily prices, with realized volatility (rolling
  return std) standing in for options-implied vol/CDS spreads (no free source
  for those was found).

Run it:
```bash
python -m data.real_data_loader     # smoke test against SVB alone, run this first
python svb_case_study.py --walk-forward --epochs 100 --device cuda
```

`svb_case_study.py` reuses the exact same tested training/evaluation functions as
`train.py` — only the data source changes — and reports the earliest day, walking
backward from SVB's actual failure, that the model's Monte Carlo Dropout mean
probability crosses a threshold. **Report whatever number that run actually
produces, not a pre-chosen figure.** The acute trigger (the March 8, 2023 loss
disclosure) was only ~2 days before closure; if there's a genuine early-warning
signal in the data, it's more likely to come from the slower-moving traditional-
layer ratios (deposit concentration, unrealized securities losses, both visible
in quarterly filings well before March 2023) than from a sudden jump a fixed
number of days out. See the script's docstring for the reasoning.

**Verification status, read before trusting this for anything real:** every URL,
field name, and CSV schema in `real_data_loader.py` was confirmed through live
web research this session (not recalled from training data), and the parsing
logic was offline-tested against real fetched content and realistic mocks — this
caught and fixed two live bugs (a BOM character the FDIC CSV embeds after every
column header, and a deprecated pandas `fillna(method=...)` call). What was
**not** tested is the actual live end-to-end network calls, since this was built
in a sandboxed environment that can't reach fdic.gov, stlouisfed.org, or
stooq.com. Run `python -m data.real_data_loader` yourself before a real run and
sanity-check the printed output.

Control-bank CERT numbers (JPM, BAC, WFC, USB) are resolved by NAME at runtime
via `RealBankDataProvider.lookup_cert_by_name`, not hardcoded — a wrong guessed
CERT would silently pull the wrong institution's data with no error, so verify
the printed matches look right before trusting a run.

## Earnings-call transcripts

There is no free, bulk, no-signup earnings-call transcript API (checked this
session — Finnhub and Financial Modeling Prep gate transcripts behind paid
tiers; sites like earningscalls.dev are free to read one at a time in a browser
but paid for programmatic access). Since the case study only needs on the order
of 20-30 transcripts, `data/earnings_call_loader.py`'s `LocalTranscriptProvider`
expects you to source them by hand (free, from a company's investor-relations
page or a site like the one above) and drop the text into
`data_cache/transcripts/{TICKER}/{quarter_label}.txt`, with an optional
`{quarter_label}.meta` sidecar containing `call_date: YYYY-MM-DD` for alignment.
Then:
```bash
python svb_case_study.py --use-transcripts --epochs 100 --device cuda
```
The extraction step needed no new code — `GroqFilingParser.extract(...)` already
took an arbitrary `filing_type` string; earnings calls just pass
`filing_type="earnings_call"` through the same tested 10-K pipeline. Institutions
with no transcripts on disk are reported and left at zero rather than blocking
the run. `APITranscriptProvider` in the same file is a documented, unverified
stub if you later get a paid transcript-API subscription and want to automate
sourcing past the manual-file approach.

## General note on all "real data" claims above

For anything sourced from `data/data_loader.py`'s `SyntheticMarketDataProvider`
(the default `train.py` path): it generates a physically-plausible panel
(mean-reverting + jump-diffusion latent stress, node-differentiated fragility +
idiosyncratic risk, lagged contagion propagation) so the whole pipeline is
runnable end-to-end without any data license — but it is **not** real market
data, and no metric produced against it should be cited as a real-world result.

## Design notes / financial intuition

Every non-trivial modeling choice is explained inline in the source as a docstring
or comment at the point it's made, including:
- why Granger causality (not correlation) defines the graph edges
- why GAT attention is a reasonable proxy for contagion transmission strength
- why the GRU is node-weight-shared rather than one-GRU-per-bank
- why Monte Carlo Dropout's *interval width*, not just its mean, is itself a risk
  signal worth reporting to a risk committee
- why the LLM layers (FinBERT vs. Groq/Llama-3) are split by document length/frequency
  rather than both handled by one model
