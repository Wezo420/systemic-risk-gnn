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

_Filled in from `outputs/` after the runs below; see the PR description._

---

## Reproduce

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # or the CPU wheel
pip install -e ".[dev]"
cp .env.example .env        # then put your free Tiingo key in TIINGO_API_KEY

pytest                      # 35 offline tests, no keys or network needed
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
