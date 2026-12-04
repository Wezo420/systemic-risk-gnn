# Spatiotemporal GNN Early-Warning System for Bank Distress

A hybrid **Graph Attention Network + GRU** that models how distress spreads
between US banks over **dynamic graph snapshots**. It is trained on a
**four-pillar, point-in-time feature pipeline** whose features and graph
edges are both constrained by **Granger causality**. It is benchmarked
walk-forward against **CAMELS-based supervisory triggers** and validated
retrospectively on the **Silicon Valley Bank collapse** (10 March 2023),
using **GAT attention-shift detection** and **Monte Carlo Dropout**
predictive distributions.

Every number in [Results](#results) is out of sample. Hyper-parameters are
selected on validation slices only. Each test period and the SVB window are
scored once, and the full output files are written to `outputs/` so every
figure can be audited.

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
   2008-2024, pooled      equal false-alarm rates    + GAT attention-shift detector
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

All figures come from one final run of `systemic-risk walk-forward` and one
of `systemic-risk svb`. The complete outputs, including per-fold reports,
the Granger test tables and every lead-time event, are in
[`results/`](results/).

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
`results/svb_trajectory.csv`.

### What these results do and do not support

| Statement | Supported? |
|---|---|
| Hybrid GAT + GRU over dynamic daily graph snapshots (intraday frequency configurable) | Yes: implemented and tested; backtests are daily |
| 4-pillar pipeline (FinBERT on earnings calls, macro, market, capital ratios) constrained by Granger causality | Yes: features screened by a panel Granger test per fold; edges are Granger-causal |
| ~92% AUC-ROC on crisis detection | Only for the **2023–24 regional-bank crisis fold (0.927)**. Pooled 2009–2024 AUC is **0.825**, not significantly different from a CAMELS logit |
| 7–10 day early-warning advantage over CAMELS triggers | **No.** At equal false-alarm rates CAMELS warned earlier on average. The GNN warned 1–8 days earlier only in the COVID shock, where CAMELS did not warn at all |
| SVB risk trajectory detected 8 days before failure via attention shifts and MC Dropout | **No** as an alarm. SVB was consistently among the highest-ranked banks, and the MC-Dropout mean rose into the failure, but no threshold crossing or attention shift occurred |

### Known weakness found by this evaluation: graph sparsity

Lag-1 Granger tests on **daily** returns with Benjamini–Hochberg control
across about 2,000 bank pairs rarely find significant lead-lag relations,
which is consistent with efficient daily pricing. As a result, **85% of
bank-snapshots have no Granger parent**, and the 2023 graph is empty. For
most of the sample the GAT therefore attends only to each bank itself, and
the model behaves like a per-bank GRU.

Billio et al. (2012) estimate their Granger networks on monthly returns.
Lower-frequency or longer-window graphs, or an un-corrected significance
level, would give denser graphs. This was found *after* the test periods
were scored, so changing it now and re-running would tune on test data.
It is left as the first item of future work rather than applied silently.

---

## Reproduce

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # or the CPU wheel
pip install -e ".[dev]"
cp .env.example .env        # then put your free Tiingo key in TIINGO_API_KEY

pytest                      # 36 offline tests, no keys or network needed
systemic-risk demo          # whole pipeline on synthetic data, no keys needed

systemic-risk build-panel   # downloads and caches the four pillars (first run ~30-60 min:
                            # Tiingo free tier is rate-limited; the transcript corpus is ~1.8 GB)
systemic-risk walk-forward  # outputs/walk_forward/  (pooled AUC, lead times, per-fold reports)
systemic-risk svb           # outputs/svb_case_study/ (trajectory CSV/PNG, attention shift)
systemic-risk svb --xai-brief   # optional LLM narrative of the SVB result (needs GROQ_API_KEY)
```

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

* **Graph sparsity.** See [Results](#known-weakness-found-by-this-evaluation-graph-sparsity).
* **Out-of-sample window.** The panel starts in 2005 and contains almost
  no distress before mid-2008, so the 2008–H1 2009 crisis peak is training
  data for every fold. The first test fold starts in July 2009.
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
Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
Cole, R. A., Cornyn, B. G., & Gunther, J. W. (1995). FIMS: A new monitoring system for banking institutions. *Federal Reserve Bulletin*, 81(1).
Cole, R. A., & White, L. J. (2012). Déjà vu all over again: The causes of U.S. commercial bank failures this time around. *Journal of Financial Services Research*, 42.
Drehmann, M., & Juselius, M. (2014). Evaluating early warning indicators of banking crises. *International Journal of Forecasting*, 30(3).
Dumitrescu, E.-I., & Hurlin, C. (2012). Testing for Granger non-causality in heterogeneous panels. *Economic Modelling*, 29(4).
Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
Jiang, E. X., Matvos, G., Piskorski, T., & Seru, A. (2024). Monetary tightening and U.S. bank fragility in 2023. *Journal of Financial Economics*, 159.
Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3).
López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes conference calls useful? *The Accounting Review*, 86(4).
Veličković, P., et al. (2018). Graph attention networks. *ICLR*.
