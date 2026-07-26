"""
data/feature_pyramid.py
========================
Assembles the four layers (Traditional, Market, Macro, Alternative/NLP)
into a single, normalized, per-node-per-timestep feature tensor that
the GAT+GRU model consumes.

Pyramid intuition
------------------
The four layers are ordered by update frequency / "how fast the truth
changes": Traditional ratios move quarterly, Market data moves
intraday, Macro indicators move daily, and Alternative/NLP signals
(headline sentiment, filing language) move as documents are published.
Stacking them into one feature vector per day lets the GAT/GRU learn
how a slow-moving structural weakness (thin capital) interacts with a
fast-moving market signal (CDS spread spike) to produce near-term risk
-- which is precisely the kind of cross-layer interaction a single-
layer model (e.g. only market data) would miss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from config import DataConfig, FeatureDims
from data.data_loader import RawPanel


@dataclass
class FeatureTensor:
    """
    node_features: [N, T, F_total] -- fully assembled, normalized
    node feature tensor ready for windowing into GRU sequences.
    feature_names: ordered list of column names, for interpretability
    in the XAI module (so an "important feature" can be reported by
    name, not just index).
    """
    node_features: np.ndarray
    feature_names: list
    tickers: list
    dates: object  # pd.DatetimeIndex
    labels: np.ndarray  # [N, T]


class ZScoreNormalizer:
    """
    Per-feature z-score normalization fit ONLY on the training slice
    and applied to val/test -- fitting on the full series would leak
    future distributional information (e.g. a future crisis's extreme
    values) into features seen during training, silently inflating
    validation performance.
    """

    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, train_slice: slice) -> "ZScoreNormalizer":
        # x: [N, T, F] -> compute stats over (N, T_train)
        train_data = x[:, train_slice, :].reshape(-1, x.shape[-1])
        self.mean_ = train_data.mean(axis=0)
        self.std_ = train_data.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Call fit() before transform().")
        return (x - self.mean_) / self.std_


class FeaturePyramidBuilder:
    """
    Orchestrates layer concatenation + normalization. The alt-data
    (NLP) layer is passed in pre-computed (from FinBERTSentimentExtractor
    and GroqFilingParser) rather than computed inline here, since those
    are expensive, I/O-bound calls that should be cached/batched
    separately from the cheap numeric-array assembly done in this class.
    """

    def __init__(self, cfg: DataConfig, feat_dims: FeatureDims):
        self.cfg = cfg
        self.feat_dims = feat_dims

    def build(self, panel: RawPanel, alt_nlp_features: Optional[np.ndarray] = None) -> FeatureTensor:
        n, t = panel.traditional.shape[0], panel.traditional.shape[1]

        # Macro layer is system-wide -> broadcast to every node so the
        # feature tensor has a uniform [N, T, F] shape for the GAT/GRU.
        macro_broadcast = np.broadcast_to(panel.macro[None, :, :], (n, t, panel.macro.shape[-1]))

        if alt_nlp_features is None:
            # If NLP extraction hasn't been run (e.g. quick experimentation
            # without hitting the Groq/FinBERT APIs), fall back to zeros
            # rather than crashing -- the model still trains on the three
            # hard-data layers alone.
            alt_nlp_features = np.zeros((n, t, self.feat_dims.alt_nlp))

        assert alt_nlp_features.shape == (n, t, self.feat_dims.alt_nlp), (
            f"alt_nlp_features shape {alt_nlp_features.shape} does not match "
            f"expected ({n}, {t}, {self.feat_dims.alt_nlp})"
        )

        stacked = np.concatenate(
            [panel.traditional, panel.market, macro_broadcast, alt_nlp_features], axis=-1
        )

        feature_names = (
            (panel.traditional_columns or ["cet1_ratio", "leverage_ratio", "lcr", "nsfr", "roa", "npl_ratio"])
            + (panel.market_columns or ["cds_spread_bps", "equity_implied_vol", "credit_spread_bps",
                                         "daily_return", "bid_ask_spread_bps"])
            + ["vix", "yield_curve_10y2y", "ted_spread", "credit_to_gdp_gap"]
            + ["finbert_sentiment", "groq_liquidity_risk", "groq_capital_concern"]
        )
        assert len(feature_names) == stacked.shape[-1], "feature_names length mismatch with assembled tensor"

        return FeatureTensor(
            node_features=stacked,
            feature_names=feature_names,
            tickers=panel.tickers,
            dates=panel.dates,
            labels=panel.labels,
        )

    @staticmethod
    def normalize(
        feat: FeatureTensor, train_slice: slice
    ) -> "tuple[FeatureTensor, ZScoreNormalizer]":
        normalizer = ZScoreNormalizer().fit(feat.node_features, train_slice)
        normalized = normalizer.transform(feat.node_features)
        return (
            FeatureTensor(
                node_features=normalized,
                feature_names=feat.feature_names,
                tickers=feat.tickers,
                dates=feat.dates,
                labels=feat.labels,
            ),
            normalizer,
        )


def make_sequence_windows(
    feat: FeatureTensor, sequence_length: int
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """
    Slides a fixed-length window over the time axis to produce GRU-ready
    sequences.

    Returns
    -------
    x_windows : [num_windows, N, sequence_length, F]
    y_windows : [num_windows, N]         label at the LAST day of each window
    end_indices : [num_windows]           the absolute time index each window ends on
                                           (kept for chronological train/val/test slicing)
    """
    n, t, f = feat.node_features.shape
    num_windows = t - sequence_length + 1
    if num_windows <= 0:
        raise ValueError(
            f"sequence_length={sequence_length} is longer than the available "
            f"time series length T={t}."
        )

    x_windows = np.zeros((num_windows, n, sequence_length, f), dtype=np.float32)
    y_windows = np.zeros((num_windows, n), dtype=np.float32)
    end_indices = np.zeros(num_windows, dtype=np.int64)

    for w in range(num_windows):
        start, end = w, w + sequence_length
        x_windows[w] = feat.node_features[:, start:end, :].astype(np.float32)
        y_windows[w] = feat.labels[:, end - 1].astype(np.float32)
        end_indices[w] = end - 1

    return x_windows, y_windows, end_indices


if __name__ == "__main__":
    from config import CONFIG
    from data.data_loader import load_panel

    panel = load_panel(CONFIG.data, CONFIG.feature_dims)
    builder = FeaturePyramidBuilder(CONFIG.data, CONFIG.feature_dims)
    feat = builder.build(panel)  # alt_nlp defaults to zeros in this smoke test
    print(f"Assembled feature tensor: {feat.node_features.shape} "
          f"({len(feat.feature_names)} features: {feat.feature_names})")

    x, y, idx = make_sequence_windows(feat, CONFIG.data.sequence_length)
    print(f"Windowed sequences: x={x.shape}, y={y.shape}, positive rate={y.mean():.3%}")
