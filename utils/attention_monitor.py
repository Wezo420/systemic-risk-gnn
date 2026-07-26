"""
utils/attention_monitor.py
============================
Detects material shifts in a target institution's GAT incoming-
attention distribution, relative to a calibrated calm-period baseline.

Why this module exists
---------------------------
The ORIGINAL svb_case_study.py's docstring already claimed the case
study reports "separately the earliest day its GAT attention weights
on incoming causal neighbors shift materially from their prior
baseline" -- but nothing in that file (or anywhere else in the repo)
actually computed such a shift; only the MC-Dropout mean-probability
threshold crossing was implemented. This module closes that specific
gap, which matters directly for the resume bullet "detecting the
bank's risk trajectory 8 days prior to failure via anomalous attention
weight shifts AND Monte Carlo Dropout predictive distributions" --
before this module, only the second half of that sentence had
supporting code.

What "a material attention shift" means here
--------------------------------------------------
On any given day, the GAT's first-layer attention coefficients
alpha_{i->target} over target's incoming causal neighbors sum to 1
(softmax over that node's neighborhood). Two summary statistics are
tracked per day, each capturing a different kind of "the model's
explanation for this node's risk just changed shape":

  * `max_weight`: the single largest incoming attention coefficient.
    A rising max_weight means the model is increasingly explaining
    the target's risk through ONE dominant neighbor -- financially,
    "this bank's risk is now being driven overwhelmingly by stress
    flowing in from one specific counterparty", which is exactly the
    kind of concentrated-contagion-channel signal a risk committee
    would want flagged.
  * `entropy`: the Shannon entropy of the incoming attention
    distribution. A FALLING entropy means attention is concentrating
    onto fewer neighbors (same underlying phenomenon as a rising
    max_weight, viewed distributionally rather than via the single
    largest weight -- entropy also stays meaningful when risk
    concentrates onto 2-3 neighbors rather than exactly one, which
    max_weight alone can miss).

Both are z-scored against a baseline fitted on an explicitly calm
period (same "calibrate once on historical/burn-in data, then hold
fixed" discipline used throughout this project -- see
data_loader.SyntheticMarketDataProvider._simulate_labels and
models.camels_baseline.CamelsBaseline._zscore_columns) rather than
re-fit on a rolling window that could itself start absorbing the
crisis it's supposed to be detecting.

A day is flagged only when BOTH statistics cross their z-score
threshold for `min_consecutive_days` in a row (default 2) -- requiring
persistence, not a single noisy day, mirrors
`CausalConfig.min_stable_fraction`'s "protect against a single noisy
window creating a spurious signal" philosophy already established
elsewhere in this codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

from utils.graph_utils import top_attention_subgraph


@dataclass
class AttentionSnapshot:
    date: str
    max_weight: float
    entropy: float
    num_neighbors: int
    top_neighbors: List[dict]   # from utils.graph_utils.top_attention_subgraph


@dataclass
class AttentionShiftResult:
    snapshots: List[AttentionSnapshot]
    baseline_max_weight_mean: float
    baseline_max_weight_std: float
    baseline_entropy_mean: float
    baseline_entropy_std: float
    first_shift_date: Optional[str]
    first_shift_index: Optional[int]


def _incoming_weights_for_node(
    edge_index: torch.Tensor, attention_weights: torch.Tensor, target_node: int
) -> np.ndarray:
    """Raw (un-topk'd) incoming attention weights for `target_node`, averaged across heads if multi-head."""
    src, dst = edge_index[0], edge_index[1]
    mask = dst == target_node
    weights = attention_weights[mask]
    if weights.numel() == 0:
        return np.array([])
    if weights.dim() > 1:
        weights = weights.mean(dim=-1)
    return weights.detach().cpu().numpy()


def _shannon_entropy(weights: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1] (1 = uniform attention over all neighbors, 0 = fully concentrated)."""
    if weights.size == 0:
        return 0.0
    p = weights / (weights.sum() + 1e-12)
    p = p[p > 1e-12]
    if p.size <= 1:
        return 0.0
    raw_entropy = -np.sum(p * np.log(p))
    return float(raw_entropy / np.log(p.size))  # normalized so entropy is comparable across days with different neighbor counts


class AttentionShiftDetector:
    """
    Fits a calm-period baseline for one target node's incoming-
    attention summary statistics, then scores subsequent days against
    it and flags the first day (persisting for `min_consecutive_days`)
    that shows a material shift.
    """

    def __init__(self, z_threshold: float = 2.0, min_consecutive_days: int = 2):
        self.z_threshold = z_threshold
        self.min_consecutive_days = min_consecutive_days

    def fit_baseline(
        self, baseline_edge_indices_and_weights: List[Tuple[torch.Tensor, torch.Tensor]], target_node: int
    ) -> Tuple[float, float, float, float]:
        max_weights, entropies = [], []
        for edge_index, attn in baseline_edge_indices_and_weights:
            w = _incoming_weights_for_node(edge_index, attn, target_node)
            if w.size == 0:
                continue
            max_weights.append(float(w.max()))
            entropies.append(_shannon_entropy(w))

        if not max_weights:
            raise ValueError(
                "No incoming edges found for target_node across the baseline period -- this node may be "
                "isolated in the causal graph (no Granger-causal parents), or target_node is wrong. "
                "Attention-shift detection needs at least a few baseline days with real incoming edges."
            )

        mw_mean, mw_std = float(np.mean(max_weights)), max(float(np.std(max_weights)), 1e-6)
        ent_mean, ent_std = float(np.mean(entropies)), max(float(np.std(entropies)), 1e-6)
        return mw_mean, mw_std, ent_mean, ent_std

    def detect(
        self,
        eval_snapshots: List[Tuple[str, torch.Tensor, torch.Tensor]],  # (date_str, edge_index, attention_weights)
        target_node: int,
        baseline_stats: Tuple[float, float, float, float],
        tickers: Optional[List[str]] = None,
    ) -> AttentionShiftResult:
        mw_mean, mw_std, ent_mean, ent_std = baseline_stats
        snapshots: List[AttentionSnapshot] = []
        shift_flags: List[bool] = []

        for date_str, edge_index, attn in eval_snapshots:
            w = _incoming_weights_for_node(edge_index, attn, target_node)
            max_w = float(w.max()) if w.size > 0 else 0.0
            entropy = _shannon_entropy(w)
            top_neighbors = top_attention_subgraph(edge_index, attn, target_node, top_k=5)
            if tickers is not None:
                for nb in top_neighbors:
                    nb["neighbor_ticker"] = tickers[nb["neighbor_node"]]

            snapshots.append(AttentionSnapshot(
                date=date_str, max_weight=max_w, entropy=entropy,
                num_neighbors=int(w.size), top_neighbors=top_neighbors,
            ))

            # Rising max_weight (concentration) AND falling entropy
            # (also concentration, viewed distributionally) both
            # indicate the SAME underlying phenomenon, so both must
            # cross their z-threshold together -- this is intentionally
            # a conjunction, not a disjunction, to keep the flag
            # specific to genuine concentration events rather than
            # firing on noise in just one of the two statistics.
            z_max = (max_w - mw_mean) / mw_std
            z_entropy = (ent_mean - entropy) / ent_std  # falling entropy -> positive z
            shift_flags.append(z_max >= self.z_threshold and z_entropy >= self.z_threshold)

        first_shift_idx = _first_persisting_true(shift_flags, self.min_consecutive_days)
        first_shift_date = snapshots[first_shift_idx].date if first_shift_idx is not None else None

        return AttentionShiftResult(
            snapshots=snapshots,
            baseline_max_weight_mean=mw_mean, baseline_max_weight_std=mw_std,
            baseline_entropy_mean=ent_mean, baseline_entropy_std=ent_std,
            first_shift_date=first_shift_date, first_shift_index=first_shift_idx,
        )


def _first_persisting_true(flags: List[bool], min_consecutive: int) -> Optional[int]:
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= min_consecutive:
            return i - min_consecutive + 1
    return None


if __name__ == "__main__":
    # Offline smoke test: synthetic ring graph, no network needed.
    # Simulates a target node (node 0) whose incoming attention is
    # uniform across 4 neighbors for the first 10 "days", then
    # abruptly concentrates onto one neighbor for the last 5 -- the
    # detector should flag the concentration onset, not the calm period.
    torch.manual_seed(0)
    edge_index = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]], dtype=torch.long)  # 4 neighbors -> node 0

    def _uniform_attn():
        return torch.tensor([0.25, 0.25, 0.25, 0.26])

    def _concentrated_attn():
        return torch.tensor([0.85, 0.05, 0.05, 0.05])

    baseline = [(edge_index, _uniform_attn()) for _ in range(10)]
    detector = AttentionShiftDetector(z_threshold=2.0, min_consecutive_days=2)
    stats = detector.fit_baseline(baseline, target_node=0)
    print(f"Baseline stats (max_weight mean/std, entropy mean/std): {stats}")

    eval_snaps = []
    for day in range(10):
        eval_snaps.append((f"2023-02-{10 + day:02d}", edge_index, _uniform_attn()))
    for day in range(5):
        eval_snaps.append((f"2023-03-{1 + day:02d}", edge_index, _concentrated_attn()))

    result = detector.detect(eval_snaps, target_node=0, baseline_stats=stats)
    print(f"First shift detected on: {result.first_shift_date} (index {result.first_shift_index})")
    assert result.first_shift_date is not None, "should have detected the concentration onset"
    assert result.first_shift_date.startswith("2023-03"), "shift should be detected in the concentrated period, not the calm baseline"
    print("\nutils/attention_monitor.py offline smoke test passed.")
