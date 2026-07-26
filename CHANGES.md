# Changes: static → dynamic data pipeline

This document records every change made in this pass, with the reasoning behind
it, for anyone (including a future you) auditing what changed and why.

## 1. New modules (automated data sourcing)

| File | What it does | Data source | Needs a key? |
|---|---|---|---|
| `data/edgar_loader.py` | Fetches real 10-K text (Item 1A/7) | SEC EDGAR | No |
| `data/news_headline_loader.py` | Fetches real news headlines for FinBERT | Google News RSS / Tavily | No / Yes (optional) |
| `data/transcript_scraper.py` | Auto-sources earnings-call transcripts | Tavily search + Playwright | Yes (optional) |
| `data/universe_loader.py` | Resolves the bank universe dynamically | FDIC BankFind + SEC | No |
| `utils/model_catalog.py` | Resolves the Groq model ID live | Groq `/models` | Yes (uses existing GROQ_API_KEY) |
| `models/camels_baseline.py` | CAMELS-style regulatory-trigger baseline | (uses existing traditional-layer data) | No |
| `utils/attention_monitor.py` | Attention-weight-shift anomaly detection | (uses the trained model's own attention output) | No |
| `data/alt_nlp_pipeline.py` | Single correct orchestrator for the real alt-NLP layer | (composes the above) | Depends on flags |
| `utils/cache.py` | Shared disk cache for all of the above | n/a | n/a |

Every URL/endpoint used above was verified via live web search or fetch during
this session (not recalled from training data) -- see each module's docstring
for the specific confirmation and its "Verification status" section for exactly
what was and wasn't tested end-to-end (this sandbox's network access is
restricted to package registries, not the live internet).

## 2. Real bugs found and fixed along the way

These aren't new features -- they're pre-existing correctness issues in the
original repo, found while wiring in the new dynamic sourcing, fixed because
leaving them would have undermined the very claims this pass is trying to make
checkable.

1. **`RawPanel` didn't carry its own column names.** `FeaturePyramidBuilder.build()`
   hardcoded the SYNTHETIC schema's traditional-layer column names
   (`cet1_ratio`, `lcr`, ...) unconditionally, so a real-data run (via
   `RealBankDataProvider`, whose actual columns are `equity_to_assets`,
   `qoq_asset_growth`, etc.) silently mislabeled its own features -- which would
   have broken `models/camels_baseline.py`'s column lookup-by-name and any
   "feature deltas by name" reporting in the XAI module. Fixed by adding
   `traditional_columns`/`market_columns` fields to `RawPanel`, populated by
   each provider with its own real schema, with a backward-compatible fallback
   for old cached `.npz` panels. See `data/data_loader.py`'s `RawPanel` docstring.

2. **`FilingRiskExtraction.to_feature_vector()` returned 3 values into a 2-slot
   destination.** `data/feature_pyramid.py` documents the alt-NLP layer's 3
   columns as `[finbert_sentiment, groq_liquidity_risk, groq_capital_concern]`
   -- but the original `svb_case_study.py`'s `build_alt_nlp_from_transcripts`
   wrote `to_feature_vector()`'s 3-element output (`[liquidity_risk,
   capital_concern, litigation_regulatory]`) starting at column 0, which
   overwrote the "finbert_sentiment" column with a **Groq** score instead of
   real sentiment, and put `litigation_regulatory_score` where
   "groq_capital_concern" was supposed to be. Fixed: `to_feature_vector()` now
   returns the 2-element subset its own (pre-existing) docstring already
   claimed it did, and `data/alt_nlp_pipeline.py` is now the single place that
   correctly assembles all three columns from their real, distinct sources.

3. **A contradiction between a comment and the code it sits above.**
   `svb_case_study.py`'s control-bank section had a comment claiming CERTs were
   "resolved by name at runtime" via `lookup_cert_by_name` -- directly above a
   hardcoded tuple list that never actually called it. Fixed:
   `build_case_study_institutions()` now genuinely calls the dynamic lookup,
   with the old hardcoded values kept only as an explicitly-labeled fallback
   used (and logged as being used) only if the live call fails.

4. **`svb_case_study.py`'s docstring promised attention-weight-shift detection
   that didn't exist.** Only the MC-Dropout probability threshold was actually
   implemented. Fixed by building `utils/attention_monitor.py` and wiring it
   into the case study's eval loop -- see the module docstring for the
   max-weight + entropy conjunction logic.

5. **`train.py`'s `--use-nlp` fed FinBERT a constant, not real data.**
   `build_alt_nlp_layer` (before this change) scored the same hardcoded
   placeholder sentence for every ticker on every day, regardless of the
   `--use-nlp` flag. This wasn't a "needs a manual step" gap like the
   transcripts issue -- it silently produced a near-constant, non-predictive
   column while looking like a real feature. Fixed: `train.py` now delegates
   to `data/alt_nlp_pipeline.py`, which fetches and scores real headlines.

6. **A day-major vs. institution-major array-alignment bug I introduced and then
   caught during testing.** My first draft of `svb_case_study.py`'s pooled
   GNN-vs-CAMELS AUROC comparison built the label array via a raw
   `panel.labels[:, train_end:].flatten()` (institution-major order) while the
   GNN probability array was naturally concatenated in day-major order from the
   per-snapshot eval loop. Caught by writing and running an end-to-end offline
   integration test on synthetic data before considering this done (see
   section 4 below) -- fixed by building all three pooled arrays
   (GNN probs / CAMELS scores / labels) from the same explicit per-snapshot
   `end_date_idx` ordering.

## 3. There is no CAMELS baseline anywhere in the original repo

The README's headline claim ("a 7 to 10 day early warning advantage over
traditional CAMELS-based regulatory triggers") had nothing to be measured
against. `models/camels_baseline.py` implements a deliberately simple,
transparent, traditional-ratios-ONLY composite trigger (no graph, no market
data, no NLP -- a fair baseline, not a strawman), calibrated with the same
anti-lookahead discipline used throughout the rest of this project, plus
`compare_lead_time()` and `compare_detection_quality()` to actually compute the
advantage. See that module's docstring for exactly which CAMELS components
(Capital, Asset quality, Earnings, Liquidity) are and aren't replicable from
public accounting data (Management and Sensitivity-to-market-risk require
supervisory judgment this pipeline has no access to, and the module says so
rather than faking them).

## 4. Testing performed

Every new module has an offline (`python -m <module>`) smoke test exercising its
non-network logic (parsing, extraction regexes, statistical calibration, name
matching) against realistic mocked data -- all pass. Beyond that, a throwaway
end-to-end integration test was run (not included in this repo -- it's not a
deliverable, just how I validated the wiring) that trains a tiny
`SpatioTemporalRiskGNN` for 2 epochs on the synthetic panel and exercises
`CamelsBaseline`, `AttentionShiftDetector`, and the full `svb_case_study.py`-style
comparison logic together, asserting array shapes align at every step. This is
what caught bug #6 above. What was NOT tested: any real network call to
sec.gov, news.google.com, api.tavily.com, banks.data.fdic.gov, data.bis.org, or
api.groq.com -- this sandbox's network access doesn't reach any of them. Run
each new module yourself on a machine with normal internet access before
trusting it for a real pipeline run.
