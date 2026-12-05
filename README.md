# Spatiotemporal GNN Early-Warning System for Bank Distress

A hybrid **Graph Attention Network + GRU** that models how distress spreads
between US banks over **dynamic graph snapshots**. It is trained on a
**four-pillar, point-in-time feature pipeline** whose features and graph
edges are both constrained by **Granger causality**. It is benchmarked
walk-forward against **CAMELS-based supervisory triggers** and validated
retrospectively on the **Silicon Valley Bank collapse** (10 March 2023),
using **GAT attention-shift detection** and **Monte Carlo Dropout**
predictive distributions.

Every tier-1 and tier-2 number in [Results](#results) is out of sample.
Hyper-parameters are selected on validation slices only. Each test period
and the SVB window are scored once, and the full output files are written
to `outputs/` so every figure can be audited. One re-run with a different
graph specification is reported separately and labelled **post-hoc**
(tier 3).

---

## Pipeline

```
 ┌──────────────────────── four pillars, point-in-time ────────────────────────┐
 │ capital    FDIC call reports -> 13 CAMELS ratios (usable 45 days after QE)   │
 │ market     Tiingo daily prices of 48 banks incl. 7 failures -> 12 features   │
 │ macro      FRED (VIX, curve, BAA spread, NFCI, STLFSI) + BIS credit gap      │
 │ sentiment  FinBERT over earnings-call transcripts (prepared remarks vs Q&A)  │
 └─────────────────────────────────────────────────────────────────────────────┘
          │                                            │
          ▼                                            ▼
 Granger feature screen                       Granger contagion graph
 Dumitrescu-Hurlin panel test of each         pairwise return Granger tests,
 feature -> change in bank distress,          Benjamini-Hochberg FDR, in-degree
 on the TRAINING window only                  cap, re-estimated monthly
          │                                            │
          └──────────────────────┬─────────────────────┘
                                 ▼
   for each of the last L=20 daily snapshots:   h_l = GAT(x_l, E_l) + W x_l
   per-bank temporal memory:                    r   = GRU(h_1 .. h_L)
   P(distress within 10 trading days) =         MLP(r), averaged over 50 MC-Dropout passes
                                 │
          ┌──────────────────────┼───────────────────────────┐
          ▼                      ▼                           ▼
   walk-forward AUC       lead time vs CAMELS at     SVB 2023: MC-Dropout trajectory
   2009-2024, pooled,     equal false-alarm rates    + GAT attention-shift detector
   + 2007-09 hold-out
```

### Label

`y[i,t] = 1` if, within the next 10 trading days, bank *i* is **closed by
the FDIC** or its equity suffers a **peak-to-trough drawdown of at least
40%**. The crash component follows the bank-equity-crash definition of
Baron, Verner & Xiong (2021). Including it matters because outright
failures of listed banks are too rare (7 in this sample) to train or test
a model on.

### Why each design choice

| Choice | Reason | Reference |
|---|---|---|
| GAT rather than GCN | a learnt weight per edge and per day, which is the quantity the SVB attention-shift detector monitors | Veličković et al. (2018), ICLR |
| GRU over snapshots | distress builds up over weeks; shared weights learn one transferable build-up pattern | Cho et al. (2014) |
| Granger edges with FDR | directed lead-lag spillovers in returns are the standard connectedness measure of systemic risk | Billio, Getmansky, Lo & Pelizzon (2012), JFE |
| Panel Granger feature screen | keeps only features that predict future distress across the panel, at each feature's native frequency | Dumitrescu & Hurlin (2012), Econ. Modelling |
| MC Dropout | approximate Bayesian predictive distribution; the interval width flags profiles unlike history | Gal & Ghahramani (2016), ICML |
| FinBERT, with Q&A scored separately | financial-domain tone; Q&A tone carries more information than scripted remarks | Araci (2019); Matsumoto, Pronk & Roelofsen (2011), TAR |
| Uninsured deposits and unrealized securities losses in CAMELS-L/S | the two vulnerabilities behind the 2023 runs | Jiang, Matvos, Piskorski & Seru (2024), JFE |
| SEER-style CAMELS logit baseline | the off-site model US supervisors actually use, rather than a straw man | Cole, Cornyn & Gunther (1995); Cole & White (2012) |
| Embargoed walk-forward evaluation | labels look 10 days ahead, so train and test must be separated by at least that much | López de Prado (2018), ch. 7 |
| Moving-block bootstrap CIs | bank-days in a crisis are not independent | Künsch (1989), Ann. Stat. |
| Equal false-positive rates for lead time | any model can warn "earlier" by alarming more often | Drehmann & Juselius (2014), IJF |

### Leakage controls

* **Publication lags.** Call reports become usable 45 days after quarter
  end, transcripts 1 day after the call, daily FRED series after 1 day,
  weekly ones after 7 days, and the BIS credit gap after 120 days.
* **Training-window-only statistics.** The Granger feature screen,
  normalisation statistics and baseline fits use the training window only.
  Tests verify that perturbing future data changes none of them.
* **Causal graphs.** Each monthly graph is estimated from trailing returns
  only.
* **Embargoes.** A 10-day embargo (the label horizon) separates fit,
  validation and test periods.
* **Survivorship.** Failed and delisted banks stay in the panel until their
  last trading day or FDIC closure. A bank enters the graph after 60 days
  of price history.

---

## Results

Results come in three tiers, and they must not be mixed:

| Tier | What | Status |
|---|---|---|
| 1. Pre-registered | walk-forward 2009–2024 and the SVB case study, original graph spec | each test period scored once |
| 2. Supplementary | 2007–09 crisis hold-out, original graph spec | added afterwards; window and design fixed before it was scored, scored once |
| 3. **Post-hoc** | all three evaluations re-run with a weekly Granger graph | specification chosen **after** tier 1 had been seen; not out-of-sample evidence |

All figures come from single runs of `systemic-risk walk-forward`,
`systemic-risk svb` and `systemic-risk crisis-2008` (tier 3: the same
commands with `--posthoc-weekly-graph`). The complete outputs, including
per-fold reports, the Granger test tables and every lead-time event, are in
[`results/`](results/) and
[`results/posthoc_weekly_graph/`](results/posthoc_weekly_graph/).

**Panel:** 48 banks × 5,033 trading days (2005-01-03 to 2024-12-31),
220,351 labelled bank-days, 947 positive bank-days and 81 distress events.

### Walk-forward benchmark (out of sample, July 2009 – December 2024)

The test periods hold 170,771 bank-days, of which 441 are positive (0.26%).
Confidence intervals come from a moving-block bootstrap over dates.

| Model | Pooled AUC-ROC [95% CI] | Pooled AUPRC | 2009-07–2010 | 2019–20 (COVID) | 2023–24 (regional-bank crisis) |
|---|---|---|---|---|---|
| **GAT + GRU (MC-Dropout mean)** | **0.825** [0.682, 0.962] | 0.041 | 0.852 | 0.581 | **0.927** |
| CAMELS composite trigger | 0.793 [0.599, 0.982] | 0.346 | 0.911 | 0.497 | 0.849 |
| CAMELS logit (SEER-style) | 0.827 [0.665, 0.980] | 0.181 | 0.874 | 0.608 | 0.876 |
| All-feature logit (no graph, no GRU) | 0.811 [0.629, 0.977] | 0.222 | 0.704 | 0.477 | 0.967 |

Folds 2011–12, 2013–15, 2016–18 and 2021–22 contain no distress labels. Their
bank-days count as negatives in the pooled metrics.

* **GNN minus CAMELS logit:** −0.002 [−0.035, 0.025]. **GNN minus CAMELS
  composite:** +0.032 [−0.034, 0.093]. Neither difference is statistically
  significant.
* **AUPRC:** the GNN's pooled AUPRC is much lower. Its scores are less
  comparable across folds, because each fold has a separately trained
  model, and pooling AUPRC across folds penalises that heavily.

### Early warning at equal false-alarm rates (5% validation FPR)

| Episode | Events | GNN: detected / mean lead | CAMELS logit: detected / mean lead | CAMELS composite: detected / mean lead |
|---|---|---|---|---|
| COVID crash, March 2020 | 20 | **8 / 1.2 days** | 0 / 0 | 0 / 0 |
| 2023–24 regional-bank crisis | 12 | 0 / 0 | **10 / 50 days** | 7 / 35 days |
| All 36 evaluable events | 36 | 9 / 0.7 days | 12 / 20 days | 9 / 15 days |

Lead times are censored at the 60-day look-back. Across all events, the
GNN's mean advantage over CAMELS is **−14.3 days vs the composite** (95% CI
[−22.9, −6.0]) and **−19.3 days vs the logit**: the CAMELS triggers warned
earlier on average.

**Caveat: the false-alarm rates were only equal on validation.** Each
threshold is set to a 5% false-alarm rate on the validation slice. On the
2023–24 test period the CAMELS score distributions shifted, and the same
thresholds alarmed on far more healthy bank-days:

| Realised test false-alarm rate | GNN | CAMELS composite | CAMELS logit | Feature logit |
|---|---|---|---|---|
| 2009-07–2010 | 1.2% | 6.5% | 10.4% | 0.4% |
| 2019–20 | 4.0% | 1.0% | 0.0% | 0.0% |
| 2023–24 | **0.7%** | **22.8%** | **38.8%** | 6.6% |

So the CAMELS logit's 50-day lead in 2023–24 came with an alarm on 39% of
healthy bank-days. That is a different operating point from the GNN, not
the same false-alarm budget. Later runs write this rate to each fold's
report (`test.<model>.false_alarm_rate`). The figures above were computed
from the saved prediction files with the same formula.

The two signals are complementary:
* The GNN reacts to market-transmitted stress, such as the COVID crash,
  where balance-sheet ratios had not yet moved.
* CAMELS ratios capture slow-building balance-sheet vulnerabilities
  (uninsured deposits, unrealized securities losses) that preceded the 2023
  failures by months.

### SVB, January – March 2023

* **Training:** 2005-01 to 2020-01. Validation covers the COVID slice
  (2020-02 to 2022-12). Scored once, out of sample.
* **MC-Dropout trajectory:** the GNN's predictive mean for SVB stayed
  between 0.29 and 0.37 through January and February. It then rose to
  **0.435 (90% interval 0.33–0.53) on 9 March**, the day before closure.
* **Cross-sectional rank:** SVB ranked in the **top 5 of about 45 active
  banks on 63% of days** and in the top 10 on 87% of days. It reached
  **#2 on 9 March**.
* **No alarm:** the GNN never crossed its alarm threshold of 0.54. That
  threshold was calibrated on COVID-era validation scores.
* **CAMELS triggers:** both alarmed from 3 January onward, driven by SVB's
  86% uninsured-deposit share and unrealized securities losses equal to
  1.14–1.24× equity.
* **Attention shift: not detected, and not detectable.** The Granger graph
  had **no edges at all** between October 2022 and March 2023 (see below),
  so SVB had no neighbours whose attention could shift. The detector
  flagged 0 of 38 control banks over the same window.

See [`results/svb_trajectory.png`](results/svb_trajectory.png) and
`results/svb_trajectory.csv`. `systemic-risk xai-brief` turns these saved
results into an LLM-written narrative
([`results/svb_brief.md`](results/svb_brief.md), Groq). It only paraphrases
the numbers and adds no evidence.

### Supplementary: the 2007–09 crisis hold-out

The expanding walk-forward cannot test the global financial crisis: before
mid-2008 the panel has too few distress events to learn from. This
evaluation therefore reverses time. It trains on data **after** the crisis
and tests on it, as a leave-one-crisis-out backcast (compare the blocked
cross-validation of Bluwstein et al., 2023). It shows whether patterns
learnt from later episodes recognise the GFC. It is **not** a real-time
forecast, because the model has seen how later crises unfolded.

* **Test:** 2007-07-02 to 2009-06-30, from the start of the subprime
  turmoil to the NBER trough. 22,176 bank-days, 486 positive, 41 events.
* **Fit:** 2009-08-13 to 2023-03-06, after a purge gap of horizon plus
  look-back (30 days).
* **Validation:** 2023-03-21 to 2024-12-31, using the same event-anchored
  rule as the walk-forward folds.
* The window and design were fixed before scoring, and the run was scored
  once (`results/crisis_2008/`).

| Model | AUC-ROC [95% CI] | AUPRC | Events detected ahead (of 41) / mean lead | Realised test false-alarm rate |
|---|---|---|---|---|
| **GAT + GRU** | **0.674** [0.534, 0.816] | 0.039 | 4 / 0.9 days | 2.8% |
| CAMELS composite | 0.730 [0.620, 0.791] | 0.056 | 7 / 9.7 days | 7.2% |
| CAMELS logit | 0.537 [0.444, 0.625] | 0.026 | 3 / 4.4 days | 5.8% |
| All-feature logit | 0.420 [0.329, 0.543] | 0.018 | 2 / 0.4 days | 6.6% |

* The GNN beats the CAMELS logit by **+0.138 AUC** (95% CI [0.023, 0.244],
  one-sided p = 0.01) and the feature logit by +0.254.
* It does not beat the CAMELS composite: the difference is −0.055
  [−0.206, 0.110].
* Mean lead-time advantage: −8.9 days vs the composite and −3.5 days vs
  the logit.
* Models trained on post-2009 crises transfer only partly to the GFC. Its
  distress was a market-wide collapse in which almost every bank crashed
  within the same few weeks (October 2008, January 2009).

### Seed robustness (10 seeds)

How much of the above depends on the GNN's random seed?
`systemic-risk multi-seed` re-ran tier 1 and tier 2 (walk-forward, 2007–09
hold-out and SVB) with seeds 42 and 1–9. The settings, graph and data were
identical, and so were the CAMELS / logit baselines, which do not depend on
the seed. Every seed is reported and none was selected
([`results/multi_seed/`](results/multi_seed/)). Seed 42, the published run,
reproduced its tier-1/2 numbers. The only difference was 0.844 instead of
0.852 on the 2009–10 fold, from GPU non-determinism.

| GNN metric | Seed 42 (published) | Mean ± sd over 10 seeds | Range |
|---|---|---|---|
| Pooled AUC 2009–2024 | 0.825 | 0.818 ± 0.043 | 0.730 – 0.877 |
| AUC 2023–24 regional-bank crisis | 0.927 | **0.912 ± 0.026** | 0.866 – 0.949 |
| AUC 2009-07–2010 | 0.852 | 0.875 ± 0.029 | 0.826 – 0.914 |
| AUC 2019–20 (COVID) | 0.581 | 0.637 ± 0.036 | 0.581 – 0.695 |
| AUC 2007–09 hold-out | 0.674 | **0.741 ± 0.067** | 0.624 – 0.837 |
| 2007–09: GNN − CAMELS logit | +0.138 | **+0.204 ± 0.067** | +0.087 – +0.301 |
| 2007–09: GNN − CAMELS composite | −0.055 | +0.011 ± 0.067 | −0.106 – +0.108 |
| Mean lead advantage vs CAMELS composite (days) | −14.3 | −11.2 ± 2.5 | −14.4 – −7.8 |
| Events warned ahead by the GNN (of 36) | 9 | 11.6 ± 3.4 | 8 – 19 |
| SVB rank among ~45 banks on 9 March | #2 | median #2.5 | #2 – #15 |
| SVB MC-Dropout mean on 9 March | 0.435 | 0.102 ± 0.121 | 0.022 – 0.435 |

What holds across seeds and what does not:
* **Robust.**
  * 2023–24 AUC of about 0.91 (above 0.86 for every seed).
  * The 2007–09 GNN beats the CAMELS logit for every seed.
  * SVB is ranked #2–#3 the day before failure in 8 of 10 seeds.
* **Robust, against the GNN.** CAMELS warned earlier on average for every
  seed (by 8–14 days vs the composite). No seed produced an SVB alarm more
  than one day ahead, or an attention shift.
* **Not robust.** Seed 42 had the *highest* SVB probability of all seeds
  (0.435; the median is about 0.07). The SVB evidence is therefore the
  cross-sectional **rank**, not the probability level. Seed 42 was also
  below average on the 2007–09 hold-out.

Re-running test periods for several seeds is a robustness check, not a
new test, so these figures do not replace the pre-registered seed-42
numbers.

### What these results do and do not support

| Statement | Supported? |
|---|---|
| Hybrid GAT + GRU over dynamic daily graph snapshots (intraday frequency configurable) | Yes: implemented and tested; backtests are daily |
| 4-pillar pipeline (FinBERT on earnings calls, macro, market, capital ratios) constrained by Granger causality | Yes: features screened by a panel Granger test per fold; edges are Granger-causal |
| ~92% AUC-ROC on crisis detection | Only for the **2023–24 regional-bank crisis fold**: 0.927 for seed 42, **0.912 ± 0.026 over 10 seeds**. Pooled 2009–2024 AUC is **0.825** (0.818 ± 0.043 over seeds), not significantly different from a CAMELS logit. On the **2007–09 crisis** hold-out it is **0.674** (0.741 ± 0.067 over seeds) |
| 7–10 day early-warning advantage over CAMELS triggers | **No.** CAMELS warned earlier on average, both 2009–2024 and in 2007–09. The GNN warned 1–8 days earlier only in the COVID shock, where CAMELS did not warn at all. In 2023–24, CAMELS's earlier warnings came with a 23–39% test false-alarm rate (see the caveat above) |
| SVB risk trajectory detected 8 days before failure via attention shifts and MC Dropout | **No** as an alarm. SVB was consistently among the highest-ranked banks, and the MC-Dropout mean rose into the failure, but no threshold crossing or attention shift occurred |

The post-hoc re-run below does not change this table, because a post-hoc
result cannot substantiate a claim.

### Known weakness: graph sparsity, and a post-hoc re-run with a weekly graph

**The weakness.** Lag-1 Granger tests on **daily** returns, with
Benjamini–Hochberg control across about 2,000 bank pairs, rarely find
significant lead-lag relations, which is consistent with efficient daily
pricing. As a result:
* **84% of active bank-days have no Granger parent**;
* the mean in-degree is 0.5;
* the graph has **no edges at all from October 2022 to March 2023**.

For most of the sample the GAT therefore attends only to each bank itself,
and the model behaves like a per-bank GRU. This was found after the tier-1
test periods had been scored.

**The post-hoc alternative (tier 3).** `config.POSTHOC_WEEKLY_GRAPH`
follows Billio et al. (2012) more closely. They test monthly returns over
36-month windows at a per-pair 5% level, without a multiple-testing
correction. Cross-stock information diffusion shows up in **weekly**
lead-lag relations (Hou, 2007). The alternative therefore uses weekly
returns, a 156-week window and per-pair p < 0.05, with the same lag order
and in-degree cap. It was specified once, before the re-run, and run once.

The resulting graph is dense enough to matter:
* 22% of bank-days have no parent;
* the mean in-degree is 3.5;
* there are about 260 edges between October 2022 and March 2023.

**Post-hoc results.** These are not out-of-sample evidence, because the
specification was chosen after the tier-1 results were seen:

| | Tier 1 (daily FDR graph) | **Tier 3, post-hoc (weekly graph)** |
|---|---|---|
| Pooled AUC 2009–2024 | 0.825 [0.682, 0.962] | 0.835 [0.685, 0.975] |
| GNN − CAMELS logit / − composite | −0.002 / +0.032 | +0.008 / +0.042 (both n.s.) |
| Pooled AUPRC | 0.041 | 0.162 |
| Fold 2009-07–2010 / 2019–20 / 2023–24 | 0.852 / 0.581 / 0.927 | 0.931 / 0.560 / **0.966** |
| 2007–09 hold-out AUC | 0.674 | 0.566 |
| Mean lead advantage vs composite / logit | −14.3 / −19.3 days | +4.3 [−2.3, 11.9] / −0.8 [−5.3, 4.4] days |
| 2023–24 events detected by GNN (of 12) | 0 | 11 (mean 53 days), **at a 29% test false-alarm rate** |
| SVB rank among ~45 banks, Jan–Mar 2023 | top 5 on 63% of days | **#2–#4 on every day** |
| SVB MC-Dropout mean on 9 March [90% interval] | 0.435 [0.33, 0.53] | **0.793 [0.66, 0.90]** |
| SVB alarm | none | from 3 January, but the threshold (0.007, set on the COVID validation slice) is degenerate |
| SVB attention shift | none (no parents) | none; 6 of 38 control banks flagged (16% false alarms) |

What the post-hoc run suggests:
* A denser graph helps where contagion was market-transmitted (2009–10,
  2023–24).
* It hurts on the 2007–09 backcast.
* It makes the SVB trajectory clearly visible (the MC mean rose from
  ~0.3 in January to 0.79, and the interval narrowed as it rose).
* It does **not** produce a calibrated alarm or an attention-shift
  signal.

Confirming the gain would need a new, untouched test period, such as data
from 2025 onwards.

---

## Reproduce

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # or the CPU wheel
pip install -e ".[dev]"
cp .env.example .env        # then put your free Tiingo key in TIINGO_API_KEY

pytest                      # offline test suite, no keys or network needed
systemic-risk demo          # whole pipeline on synthetic data, no keys needed

systemic-risk build-panel   # downloads and caches the four pillars (first run ~30-60 min:
                            # Tiingo free tier is rate-limited; the transcript corpus is ~1.8 GB)
systemic-risk walk-forward  # outputs/walk_forward/  (pooled AUC, lead times, per-fold reports)
systemic-risk svb           # outputs/svb_case_study/ (trajectory CSV/PNG, attention shift)
systemic-risk crisis-2008   # outputs/crisis_2008/   (2007-09 hold-out, trained on later data)
systemic-risk multi-seed --seeds 42,1,2,3,4,5,6,7,8,9   # seed robustness of all three
                            # (resumable; run seed groups as parallel processes to fill the GPU)

systemic-risk walk-forward --posthoc-weekly-graph   # POST-HOC graph spec; writes to
                            # outputs/posthoc_weekly_graph/... and labels every results file
systemic-risk xai-brief --results-dir results       # optional Groq narrative of SAVED SVB
                            # results (needs GROQ_API_KEY; does not re-score anything)
```

On a single RTX-class GPU the walk-forward takes about 6 minutes and the
other evaluations take 1–3 minutes each.

Options: `--no-tune` uses the defaults only, without nested selection;
`--frequency 1h` builds hourly snapshots from Tiingo IEX bars, which only
cover recent years and are intended for monitoring, not the backtests.
Running on `--device cpu` works but is slower.

### Data sources (all free)

| Pillar | Source | Key |
|---|---|---|
| Prices (active and delisted, e.g. `SIVBQ`, `FRCB`) | Tiingo EOD API | `TIINGO_API_KEY` (free) |
| Call reports, failure list | FDIC BankFind API | none |
| Macro | FRED CSV endpoint, BIS data portal | none |
| Earnings-call transcripts | Hugging Face dataset `kurry/sp500_earnings_transcripts` | none |
| FinBERT | `ProsusAI/finbert` | none |

Raw data and caches live in `data_cache/` (git-ignored) and are never
redistributed.

## Repository layout

```
systemic_risk/
  config.py              every tunable constant (typed dataclasses); secrets only from env
  cli.py                 `systemic-risk` entry point
  data/
    universe.py          48 verified banks (ticker, Tiingo symbol, FDIC CERT, failure date)
    sources/             tiingo.py, fdic.py, macro.py, transcripts.py
    market.py            market pillar      sentiment.py   FinBERT pillar
    labels.py            distress labels and events
    panel.py             point-in-time panel assembly, activity mask, cache
    synthetic.py         synthetic panel for tests and the demo
  features/
    granger.py           Granger F-test, BH-FDR, dynamic graphs, Dumitrescu-Hurlin screen
    pyramid.py           train-only normalisation and missingness indicators
  graph/snapshots.py     dynamic snapshots and disjoint-union batching
  models/
    gat_gru.py           SpatioTemporalGNN and MCDropoutPredictor
    camels.py            CAMELS composite trigger, CAMELS logit, feature logit
  training/              trainer (masked weighted BCE, early stopping), split pipeline
  evaluation/            walk_forward.py, metrics.py, attention_shift.py, svb_case_study.py
  extras/                optional: Groq 10-K parser and XAI brief, EDGAR, news, scrapers
tests/                   offline pytest suite (CI: .github/workflows/ci.yml)
```

## Limitations

* **Graph sparsity.** See [Results](#known-weakness-graph-sparsity-and-a-post-hoc-re-run-with-a-weekly-graph).
  The weekly-graph fix is post-hoc and still needs an untouched test period.
* **Out-of-sample window.** The panel starts in 2005 and contains almost
  no distress before mid-2008. The 2008–H1 2009 crisis peak is therefore
  training data for every walk-forward fold, whose first test starts in July
  2009. The crisis is tested only by the backcast hold-out, which trains on
  later data.
* **Hyper-parameter grid.** The four tuning candidates were chosen in a
  validation-only exploration. Some of those validation slices covered
  2008–09, so the 2007–09 hold-out is not perfectly untouched in the way the
  2009–2024 test folds are.
* **Alarm calibration under distribution shift.** Thresholds set on
  validation do not hold their false-alarm rate on test periods with a
  different score distribution (see the lead-time caveat).
* **Failure coverage.** Several large 2008–10 failures (Washington Mutual,
  IndyMac, Colonial, Downey, ...) have no reliable free price history, so 7
  listed failures remain. Most positive labels therefore come from equity
  crashes rather than closures.
* **Transcript coverage.** Earnings calls are only available for S&P 500
  constituents in the corpus. Smaller banks carry a missing-sentiment
  indicator instead.
* **Frequency.** Free intraday history for delisted banks does not exist,
  so every reported backtest uses daily snapshots.
* **Macro vintages.** Weekly NFCI/STLFSI are latest-vintage values, not
  real-time vintages; their revisions are small.

## References

Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
Baron, M., Verner, E., & Xiong, W. (2021). Banking crises without panics. *Quarterly Journal of Economics*, 136(1).
Billio, M., Getmansky, M., Lo, A. W., & Pelizzon, L. (2012). Econometric measures of connectedness and systemic risk in the finance and insurance sectors. *Journal of Financial Economics*, 104(3).
Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1).
Bluwstein, K., Buckmann, M., Joseph, A., Kapadia, S., & Şimşek, Ö. (2023). Credit growth, the yield curve and financial crisis prediction: Evidence from a machine learning approach. *Journal of International Economics*, 145, 103773.
Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
Cole, R. A., Cornyn, B. G., & Gunther, J. W. (1995). FIMS: A new monitoring system for banking institutions. *Federal Reserve Bulletin*, 81(1).
Cole, R. A., & White, L. J. (2012). Déjà vu all over again: The causes of U.S. commercial bank failures this time around. *Journal of Financial Services Research*, 42.
Drehmann, M., & Juselius, M. (2014). Evaluating early warning indicators of banking crises. *International Journal of Forecasting*, 30(3).
Dumitrescu, E.-I., & Hurlin, C. (2012). Testing for Granger non-causality in heterogeneous panels. *Economic Modelling*, 29(4).
Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
Hou, K. (2007). Industry information diffusion and the lead-lag effect in stock returns. *Review of Financial Studies*, 20(4), 1113–1138.
Jiang, E. X., Matvos, G., Piskorski, T., & Seru, A. (2024). Monetary tightening and U.S. bank fragility in 2023. *Journal of Financial Economics*, 159.
Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3).
López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes conference calls useful? *The Accounting Review*, 86(4).
Veličković, P., et al. (2018). Graph attention networks. *ICLR*.
