"""
config.py
=========
Single source of truth for every tunable constant in the pipeline.

Rationale for centralizing config as dataclasses (instead of a loose
dict or scattered constants):
    1. Type hints give you autocomplete + static checking on every field.
    2. Dataclasses are trivially serializable to/from YAML/JSON for
       experiment tracking (see `to_dict`).
    3. Keeping GNN, causal-discovery, and LLM settings in separate
       dataclasses mirrors the modular architecture of the project,
       so changing one subsystem's hyperparameters never risks
       touching another's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()  # picks up a local .env file if present (GROQ_API_KEY, etc.)


# --------------------------------------------------------------------------- #
# Data / Feature Pyramid configuration
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    # Universe of banks/institutions tracked as graph nodes.
    tickers: List[str] = field(default_factory=lambda: [
        "JPM", "BAC", "C", "WFC", "GS", "MS", "USB", "PNC", "TFC", "SCHW",
        "DB", "CS", "UBS", "BNP", "SAN", "HSBC", "BARC", "SMFG", "MUFG", "ICBC",
    ])

    # Lookback window (trading days) fed to the temporal (GRU) branch.
    # 7-10 day-ahead prediction requires enough history for the GRU to
    # learn a "risk momentum" signal; 60 days (~1 quarter) is the
    # conventional lower bound used in early-warning-system literature.
    sequence_length: int = 60

    # Prediction horizon in trading days. This is the core business
    # requirement: flag stress 7-10 days before it manifests, giving
    # regulators/risk desks a actionable lead time.
    horizon_days: int = 10

    # Rolling window (days) used for Granger causality edge discovery.
    # Shorter than sequence_length so the causal skeleton can be
    # recomputed more frequently than the GNN retrains.
    causal_window: int = 120

    # Minimum total synthetic panel length (trading days). Bumped up from
    # an earlier 750-day default: with rare, temporally-clustered crisis
    # events, a short panel has a real chance that an entire chronological
    # val/test slice (or even a whole walk-forward fold) lands in a calm
    # period with zero positive labels, which makes AUROC/AUPRC undefined
    # for that slice. ~12 trading years gives enough length that this
    # becomes very unlikely regardless of random seed.
    min_total_days: int = 3000

    # Idiosyncratic (bank-specific) risk component, mixed in ADDITIVELY
    # with the shared systemic stress factor when generating both the
    # features and the labels. Without this, every node's "true risk"
    # is just a scaled copy of the same shared series, which (a) makes
    # institution-level prediction a trivial/degenerate problem no
    # matter how good the GNN is, and (b) is why the identical-labels
    # bug happened in the first place -- scaling a shared series by a
    # positive per-node constant does not change WHICH days cross a
    # per-node quantile of that same series. Idiosyncratic risk is what
    # makes "this specific bank is fragile" a meaningfully different
    # question from "the whole system is stressed today".
    idiosyncratic_weight: float = 0.8

    # Number of INITIAL days used purely to calibrate each node's fixed
    # distress threshold (a burn-in/"regulator calibrates the trigger
    # level once, then applies it going forward" period). The threshold
    # is computed ONLY from this window and then applied as a fixed
    # constant across the entire series, including the calibration
    # period itself. This avoids the lookahead bug where a whole-series
    # quantile threshold "knows" about calm periods that, from an
    # earlier point in time, hadn't happened yet.
    distress_calibration_days: int = 500
    distress_quantile: float = 0.88

    # Fraction of the timeline held out for validation / test, walked
    # forward chronologically (never shuffled -- this is time series).
    val_fraction: float = 0.15
    test_fraction: float = 0.15

    # Number of walk-forward (expanding-window) cross-validation folds
    # used by train.py's --walk-forward mode. Each fold trains on all
    # data strictly before the fold's evaluation window and evaluates
    # on the next chronological chunk, which is the standard way to get
    # a defensible AUC estimate on rare, clustered financial events
    # rather than relying on a single chronological split that may or
    # may not happen to contain enough positive examples.
    n_cv_folds: int = 4

    # Random seed for synthetic data generation / reproducibility.
    seed: int = 42

    # Directory for cached raw + processed data.
    data_dir: str = "./data_cache"


# --------------------------------------------------------------------------- #
# FinBERT (headline sentiment) configuration
# --------------------------------------------------------------------------- #
@dataclass
class FinBERTConfig:
    # ProsusAI/finbert is trained specifically on financial-domain text
    # (analyst reports, earnings calls) rather than general-purpose
    # sentiment, which matters a lot for short, jargon-heavy headlines
    # like "Bank X downgraded to junk on liquidity concerns".
    model_name: str = "ProsusAI/finbert"
    max_length: int = 64          # headlines are short; keep inference fast
    batch_size: int = 32
    device: str = "cuda" if os.environ.get("USE_CUDA", "1") == "1" else "cpu"


# --------------------------------------------------------------------------- #
# Groq (Llama-3 70B) configuration -- used for BOTH long-document IE
# and the downstream XAI "Intelligence Brief" generation.
# --------------------------------------------------------------------------- #
@dataclass
class GroqConfig:
    api_key: Optional[str] = os.environ.get("GROQ_API_KEY")

    # NOTE (checked July 2026): Groq's model catalog moves fast. The model
    # originally used here, "llama3-70b-8192", has been fully decommissioned.
    # "llama-3.3-70b-versatile" is still live as of this writing but was
    # already flagged for deprecation in favor of "openai/gpt-oss-120b",
    # which is Groq's own recommended replacement (comparable quality,
    # faster, cheaper) -- so we default to that instead. Before a real
    # training/demo run, verify the current catalog with:
    #   curl https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"
    # or console.groq.com/docs/deprecations, and update these two strings.
    model_ie: str = "openai/gpt-oss-120b"       # long-form information extraction
    model_xai: str = "openai/gpt-oss-120b"      # intelligence brief generation

    # Fallback preference order if the primary model above has been
    # deprecated by the time this runs -- see utils/model_catalog.py,
    # which queries Groq's live /models catalog and picks the first
    # ID from this list that's still actually available, instead of
    # trusting a hardcoded string that (as this file's own history
    # shows) silently goes stale. Kept as a plain list here, not a
    # network call, so importing config.py never has a side effect.
    model_fallback_chain: List[str] = field(default_factory=lambda: [
        "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile",
    ])
    # When True, GroqFilingParser/GroqXAIAgent call utils.model_catalog
    # .resolve_groq_model() once at construction time (a single,
    # 6h-cached /models call) instead of using model_ie/model_xai
    # unchecked. Set False to force the exact hardcoded strings above
    # (e.g. for a reproducible experiment pinned to a specific model).
    resolve_dynamic_models: bool = True

    temperature_ie: float = 0.0    # deterministic extraction, no creativity
    temperature_xai: float = 0.3   # a little latitude for readable prose

    max_tokens_ie: int = 1024
    max_tokens_xai: int = 700

    # 10-Ks can run 50k+ tokens; we chunk and only send the sections
    # that matter (Item 1A Risk Factors, Item 7 MD&A, liquidity notes).
    max_chars_per_chunk: int = 12_000

    request_timeout_s: int = 30
    max_retries: int = 3


# --------------------------------------------------------------------------- #
# Feature Pyramid dimensionality (per-node, per-timestep feature vector)
# --------------------------------------------------------------------------- #
@dataclass
class FeatureDims:
    traditional: int = 6   # CET1 ratio, leverage ratio, LCR, NSFR, ROA, NPL ratio
    market: int = 5        # CDS spread, equity vol, credit spread, stock return, bid-ask spread
    macro: int = 4         # VIX, 10Y-2Y yield spread, TED spread, credit-to-GDP gap
    alt_nlp: int = 3       # FinBERT sentiment score, Groq risk-factor score, Groq litigation/liquidity flag score

    @property
    def total(self) -> int:
        return self.traditional + self.market + self.macro + self.alt_nlp


# --------------------------------------------------------------------------- #
# Causal discovery (Granger causality) configuration
# --------------------------------------------------------------------------- #
@dataclass
class CausalConfig:
    max_lag: int = 5              # test causality up to 5 lagged days
    significance_level: float = 0.05
    # A directed edge i -> j is kept only if it is significant in a
    # MAJORITY of rolling windows, which protects against a single
    # noisy window creating a spurious permanent edge.
    min_stable_fraction: float = 0.6
    # Cap on out-degree per node so the GAT doesn't drown a node's
    # signal in hundreds of weak causal parents (keeps attention
    # interpretable and compute tractable).
    max_causal_parents: int = 12
    # How often (in trading days) the causal skeleton is fully
    # recomputed in DYNAMIC graph mode (see GrangerCausalityDiscovery.
    # discover_dynamic and train.py's --dynamic-graph). Each period's
    # graph is built ONLY from the `causal_window` days trailing that
    # period's start, so recomputing periodically makes the graph the
    # model sees at day T reflect the actually-observed lead-lag
    # structure as of T, not a single skeleton frozen for the whole run.
    dynamic_recompute_stride_days: int = 60


# --------------------------------------------------------------------------- #
# GAT + GRU spatiotemporal model configuration
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    in_channels: int = FeatureDims().total
    gat_hidden_channels: int = 64
    gat_out_channels: int = 64
    gat_heads: int = 4
    gat_dropout: float = 0.3          # kept ON at inference for MC Dropout
    gru_hidden_size: int = 64
    mlp_hidden: int = 32
    num_gat_layers: int = 2
    mc_dropout_passes: int = 50       # stochastic forward passes for MC Dropout


# --------------------------------------------------------------------------- #
# Training configuration
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    epochs: int = 100
    # Number of graph-snapshot windows accumulated into one optimizer
    # step. The model architecturally processes one window (one full
    # temporal graph) per forward pass, but averaging the loss over
    # `windows_per_step` windows before calling optimizer.step() gives a
    # much lower-variance gradient estimate than pure window-by-window
    # SGD (batch_size=1), which is what caused the earlier run's
    # non-decreasing, oscillating training loss.
    windows_per_step: int = 8
    learning_rate: float = 5e-4
    weight_decay: float = 5e-4
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    # ReduceLROnPlateau: halves the learning rate whenever validation
    # loss stops improving for this many epochs, which helps the model
    # settle rather than continuing to oscillate at a fixed step size
    # once it's near a local optimum.
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    # Crises are rare events -> severe class imbalance. This is the
    # positive-class weight for the BCE loss (computed dynamically from
    # the training set in train.py, but capped here as a safety bound).
    max_pos_weight: float = 15.0
    checkpoint_dir: str = "./checkpoints"
    device: str = "cuda" if os.environ.get("USE_CUDA", "1") == "1" else "cpu"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    finbert: FinBERTConfig = field(default_factory=FinBERTConfig)
    groq: GroqConfig = field(default_factory=GroqConfig)
    feature_dims: FeatureDims = field(default_factory=FeatureDims)
    causal: CausalConfig = field(default_factory=CausalConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


CONFIG = Config()
