"""
systemic_risk/config.py
=======================
Single source of truth for every tunable constant in the core pipeline.

Configuration is organised as typed dataclasses, one per subsystem
(data, labels, Granger causality, model, training, evaluation, case
study). This mirrors the modular architecture: changing a training
hyper-parameter can never silently alter how the data panel is built.
`Config.to_dict()` is stored inside every checkpoint and results file so
each reported number can be traced to the exact settings that produced it.

Secrets policy
--------------
No credential is ever hard-coded here. API keys are read from the
process environment (optionally populated from a local, git-ignored
`.env` file via `load_env()`), and `require_env()` raises an actionable
error that names the variable to set without echoing any value.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# Repository root (one level above this package). Used to locate `.env`
# and the default cache/output directories regardless of the CWD.
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Load `<repo>/.env` into os.environ if python-dotenv and the file exist.

    Existing environment variables always win (override=False), so CI or a
    shell export can supersede the file. Safe to call many times.
    """
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
        return
    load_dotenv(dotenv_path=env_path, override=False)


def require_env(name: str, how_to_get: str) -> str:
    """Return a required secret from the environment or fail with instructions.

    The value is never printed or logged; only the variable *name* appears
    in the error message.
    """
    load_env()
    value = os.environ.get(name, "").strip()
    if not value or value.startswith("your_"):
        raise RuntimeError(
            f"Environment variable {name} is not set. {how_to_get} "
            f"Put it in {REPO_ROOT / '.env'} as `{name}=...` (that file is git-ignored)."
        )
    return value


def default_device() -> str:
    """Prefer CUDA when available unless USE_CUDA=0 is set."""
    load_env()
    if os.environ.get("USE_CUDA", "1") == "0":
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


# --------------------------------------------------------------------------- #
# Data panel
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    # Sample period. 2005 gives ~3 years of calm history before the GFC so
    # the earliest walk-forward fold has a meaningful training set.
    start_date: str = "2005-01-03"
    end_date: str = "2024-12-31"

    # Snapshot frequency: "1d" (daily, used for every reported backtest,
    # since it is the finest granularity freely available back to 2005 for
    # delisted banks) or "1h" (hourly bars: Tiingo IEX intraday data, which
    # only reaches back a few years; intended for
    # live monitoring).
    frequency: str = "1d"

    cache_dir: str = str(REPO_ROOT / "data_cache")

    # ---- Point-in-time publication lags (calendar days) ----------------
    # A value is only usable once it has actually been published. Using a
    # quarter-end call report on the quarter-end date itself would leak
    # ~5-8 weeks of future information into every feature.
    call_report_lag_days: int = 45   # FFIEC filing deadline is 30-35 days after quarter end
    transcript_lag_days: int = 1     # call text is usable the trading day after the call
    daily_macro_lag_days: int = 1    # FRED daily series: use yesterday's close
    weekly_macro_lag_days: int = 7   # NFCI / STLFSI are released ~a week after their reference date
    bis_credit_gap_lag_days: int = 120  # BIS publishes the quarterly credit gap with a ~1-quarter delay

    # A bank enters the graph only after this many trading days of price
    # history, so rolling features (volatility, drawdown) are well defined.
    min_history_days: int = 60

    # Rolling windows (trading days) for market features.
    short_window: int = 20
    long_window: int = 60
    drawdown_window: int = 252


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
@dataclass
class LabelConfig:
    # y[i, t] = 1 iff, within the next `horizon_days` trading days, bank i
    #   (a) is closed by its regulator (FDIC failure date), OR
    #   (b) suffers a peak-to-trough equity drawdown >= `crash_drawdown`.
    horizon_days: int = 10
    crash_drawdown: float = 0.40
    # Distinct crash episodes closer than this are merged into one event
    # for lead-time analysis (so one crisis is not double counted).
    event_merge_days: int = 60


# --------------------------------------------------------------------------- #
# Granger causality: constrains BOTH the graph edges and the feature set
# --------------------------------------------------------------------------- #
@dataclass
class GrangerConfig:
    # ---- Edges (Billio, Getmansky, Lo & Pelizzon, 2012, JFE) ------------
    # Directed edge i -> j if lagged returns of i predict returns of j
    # beyond j's own lags. A fixed lag order (no "best lag" fishing over
    # 1..5, which would inflate false positives) plus Benjamini-Hochberg
    # FDR control across all ordered pairs.
    edge_lag: int = 1
    edge_alpha: float = 0.05
    edge_fdr: bool = True
    edge_window_days: int = 252        # trailing year of returns per graph
    # Returns are summed over non-overlapping blocks of this many trading
    # days before testing (1 = daily returns). See POSTHOC_WEEKLY_GRAPH.
    edge_sampling_days: int = 1
    edge_recompute_days: int = 21      # graph re-estimated monthly -> dynamic snapshots
    max_parents: int = 8               # in-degree cap keeps attention interpretable

    # ---- Features (Dumitrescu & Hurlin, 2012, Economic Modelling) -------
    # A candidate feature is kept only if it panel-Granger-causes the
    # banks' distress proxy (equity drawdown) on the TRAINING window.
    feature_lag: int = 2
    feature_alpha: float = 0.05
    # Each pillar keeps at least this many features (its most significant
    # ones) so a pillar is never silently dropped; the p-values are logged
    # and reported so it is visible when a kept feature is not significant.
    min_features_per_pillar: int = 1
    min_obs_per_bank: int = 40


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    in_channels: int = 0            # set at runtime from the selected features
    gat_hidden: int = 32
    gat_heads: int = 4
    gat_layers: int = 2
    gru_hidden: int = 64
    mlp_hidden: int = 32
    dropout: float = 0.2            # also the Monte Carlo Dropout rate at inference
    mc_passes: int = 50


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    sequence_length: int = 20       # look-back window (trading days) per snapshot sequence
    epochs: int = 40
    batch_windows: int = 32         # snapshot windows per optimiser step
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 6
    max_pos_weight: float = 50.0    # cap on the inverse-frequency positive-class weight
    seed: int = 42
    device: str = field(default_factory=default_device)
    # Training windows are subsampled with this stride (1 = every day).
    # Consecutive windows overlap by sequence_length-1 days, so a stride of
    # 2 halves compute with negligible information loss.
    train_stride: int = 2


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@dataclass
class EvalConfig:
    # Expanding-window walk-forward: fold k trains on everything before
    # test_starts[k] (minus an embargo) and tests on [test_starts[k],
    # test_starts[k+1]). Out-of-sample predictions from every fold are
    # pooled into ONE AUC-ROC.
    #
    # The panel starts in 2005 and its first distress events after 2006 are
    # the mid-2008 regional-bank crashes. A fold needs >= min_train_events
    # events in its FIT window (see below), which first holds for a test
    # start of July 2009, so the 2008-H1 2009 crisis peak is training data for
    # every fold and is never scored out of sample. This schedule was fixed
    # from event counts in the training labels, before any model was run.
    test_starts: Tuple[str, ...] = ("2009-07-01", "2011-01-03", "2013-01-02", "2016-01-04",
                                    "2019-01-02", "2021-01-04", "2023-01-03")
    test_end: str = "2024-12-31"
    # Gap between the last training label and the first test day: labels
    # look `horizon_days` ahead, so without this embargo the final training
    # labels would overlap the test period (Lopez de Prado, 2018, ch. 7).
    embargo_days: int = 10
    # A fold is only evaluated if its FIT window contains at least this many
    # distinct distress events: a model cannot learn what distress looks like
    # from a window without any. This rule depends only on training labels,
    # never on test outcomes, and skipped folds are listed in the report.
    min_train_events: int = 5
    # Validation slice used for early stopping, hyper-parameter selection and
    # alarm-threshold calibration (never the test span). Distress is
    # concentrated in a few crises, so a slice defined as a fixed share of
    # TIME often contains no positive label at all (e.g. 2016-2018). The
    # slice is therefore defined by EVENTS: it starts just before the
    # `val_events` most recent pre-test distress events (bank-level), so every
    # validation slice contains the most recent crisis and training keeps as
    # much history as possible. Only labels dated before the test are used.
    val_events: int = 5

    # Alarm thresholds for lead-time analysis are chosen on VALIDATION data
    # so that each model raises false alarms on the same fraction of
    # negative bank-days. Comparing lead times at equal false-alarm rates
    # is what makes "earlier warning" a fair comparison.
    alarm_fpr: float = 0.05
    lead_lookback_days: int = 60    # how far before an event we look for a sustained alarm
    alarm_gap_tolerance: int = 2    # alarm runs may contain gaps of up to this many days

    bootstrap_samples: int = 1000
    bootstrap_block_days: int = 20  # moving-block bootstrap preserves time clustering

    # Nested hyper-parameter selection: in EVERY fold (and in the SVB study)
    # each candidate below is trained on the fit window and scored on that
    # fold's validation slice; the candidate with the best validation AUPRC
    # is the only one ever applied to the test period. Keys are
    # "<section>.<field>" overrides of this config; {} = the defaults above.
    #
    # The candidates were chosen from a validation-only exploration (no test
    # period scored): with ~500 positive bank-days concentrated in a few
    # crises, the default network over-fits within a few epochs, so stronger
    # dropout / weight decay and a smaller network are included.
    # Supplementary 2008 crisis hold-out (`systemic-risk crisis-2008`). The
    # expanding walk-forward cannot test the 2007-09 crisis (too few earlier
    # distress events to learn from), so this evaluation trains on data
    # AFTER the crisis and tests on it: a "leave-one-crisis-out" backcast
    # (cf. the blocked cross-validation in Bluwstein et al., 2023, JIE). It
    # is NOT a real-time forecast: the model has seen how later crises
    # unfolded. Window = start of the subprime turmoil (July 2007) to the
    # NBER recession trough (June 2009); fixed before the window was scored.
    crisis_holdout: Tuple[str, str] = ("2007-07-02", "2009-06-30")

    # Free-text provenance note copied into every results file (e.g. marks a
    # post-hoc re-run). Empty for the pre-registered evaluation.
    run_note: str = ""

    tuning_grid: Tuple[dict, ...] = (
        {},
        {"model.dropout": 0.5, "train.weight_decay": 1e-2},
        {"model.gat_hidden": 16, "model.gru_hidden": 32, "model.mlp_hidden": 16,
         "model.dropout": 0.5, "train.weight_decay": 1e-2},
        {"train.learning_rate": 3e-4, "model.dropout": 0.5, "train.weight_decay": 1e-2},
    )


# --------------------------------------------------------------------------- #
# SVB retrospective case study
# --------------------------------------------------------------------------- #
@dataclass
class CaseStudyConfig:
    target_ticker: str = "SIVB"
    failure_date: str = "2023-03-10"
    # Training uses only data before eval_start minus the label-horizon
    # embargo (i.e. through mid-December 2022).
    eval_start: str = "2023-01-03"
    eval_end: str = "2023-03-09"    # last trading day before the FDIC closure
    attention_baseline_days: int = 60   # calm-period days used to calibrate attention statistics
    attention_z_threshold: float = 2.0
    attention_min_consecutive: int = 2


# --------------------------------------------------------------------------- #
# Post-hoc graph specification
# --------------------------------------------------------------------------- #
# The pre-registered edge test (daily returns, lag 1, BH-FDR over all
# ~2,000 ordered pairs) turned out to be nearly empty: 85% of bank-days
# had no Granger parent and there were no edges at all from Oct 2022 to
# Mar 2023. This was found AFTER the test periods were scored, so any
# re-run with a different graph is post-hoc and is reported separately
# (results/posthoc_weekly_graph/), never in place of the original numbers.
#
# The alternative follows Billio et al. (2012) more closely: they test
# monthly returns over 36-month windows at a per-pair 5% level without a
# multiple-testing correction. Daily lead-lag between liquid bank stocks
# is almost fully arbitraged within a day, whereas cross-stock information
# diffusion is documented at the WEEKLY horizon (Hou, 2007, RFS). Hence:
# weekly returns, a 156-week (3-year) window, per-pair p < 0.05, the same
# lag order and in-degree cap. Specified once, run once.
POSTHOC_WEEKLY_GRAPH = {
    "granger.edge_sampling_days": 5,
    "granger.edge_window_days": 780,
    "granger.edge_fdr": False,
}


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    granger: GrangerConfig = field(default_factory=GrangerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    case_study: CaseStudyConfig = field(default_factory=CaseStudyConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Store paths relative to the repository so result files never embed
        # local (user-specific) absolute paths.
        try:
            d["data"]["cache_dir"] = Path(d["data"]["cache_dir"]).resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            d["data"]["cache_dir"] = Path(d["data"]["cache_dir"]).name
        return d


def get_config() -> Config:
    """Fresh, independent config object (callers may mutate their copy)."""
    return Config()
