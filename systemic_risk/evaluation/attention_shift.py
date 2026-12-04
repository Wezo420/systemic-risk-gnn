"""
systemic_risk/evaluation/attention_shift.py
===========================================
Detects anomalous shifts in the GAT attention weights around a bank.

What is monitored
-----------------
On each day the first GAT layer distributes a target bank's attention
(softmax, summing to 1) over itself (self-loop) and its Granger-causal
parents. Three statistics summarise that distribution:

  max_weight      largest attention weight on any single parent. A rise means the
                  model increasingly explains the bank's state through ONE
                  counterparty, i.e. a concentrated transmission channel.
  entropy         normalised Shannon entropy over the parents (1 = uniform,
                  0 = fully concentrated). A fall is the same concentration seen
                  distributionally; it also catches concentration onto 2-3 parents.
  neighbor_share  1 - self-attention: how much the bank's representation is driven
                  by its neighbours rather than by its own features.

Detection rule (fixed in advance, not tuned on the SVB outcome)
---------------------------------------------------------------
Each statistic is z-scored against a calm baseline period of
`baseline_days` BEFORE the evaluation window. A day is anomalous when
max_weight rises AND entropy falls by at least `z_threshold` standard
deviations together (a conjunction, so noise in one statistic alone
cannot trigger it). If the bank has fewer than two parents for most of
the baseline, entropy is undefined and the rule falls back to
|z(neighbor_share)| >= z_threshold. A shift is reported on the first
day the condition holds for `min_consecutive` consecutive days.

To make the result interpretable, the same detector is run on every
other bank over the same window: the share of those banks that also get
flagged is the detector's empirical false-alarm rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class AttentionStats:
    max_weight: float
    entropy: float
    neighbor_share: float
    n_parents: int
    top_parents: List[tuple] = field(default_factory=list)   # (parent node, weight)


def node_attention_stats(edge_index, alpha, node: int, top_k: int = 3) -> AttentionStats:
    """Incoming attention statistics of `node` from one snapshot's (edge_index, alpha)."""
    ei = np.asarray(edge_index)
    a = np.asarray(alpha)
    if a.ndim > 1:
        a = a.mean(axis=-1)                    # average heads
    inc = ei[1] == node
    src, w = ei[0, inc], a[inc]
    self_w = float(w[src == node].sum())
    par, pw = src[src != node], w[src != node]
    if pw.size == 0:
        return AttentionStats(0.0, 0.0, 1.0 - self_w if w.size else 0.0, 0, [])
    p = pw / max(pw.sum(), 1e-12)
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    order = np.argsort(-pw)[:top_k]
    return AttentionStats(float(pw.max()), ent, float(pw.sum()), int(pw.size),
                          [(int(par[k]), float(pw[k])) for k in order])


@dataclass
class ShiftResult:
    node: int
    dates: List[str]
    stats: List[AttentionStats]
    z_max: np.ndarray
    z_entropy: np.ndarray
    z_share: np.ndarray
    rule: str                      # "concentration" or "neighbor_share"
    flags: np.ndarray
    first_shift_index: Optional[int]

    @property
    def first_shift_date(self) -> Optional[str]:
        return self.dates[self.first_shift_index] if self.first_shift_index is not None else None


def _z(values: np.ndarray, base: np.ndarray) -> np.ndarray:
    mu, sd = float(np.mean(base)), float(np.std(base))
    return (values - mu) / max(sd, 1e-6)


def first_persistent(flags: np.ndarray, k: int) -> Optional[int]:
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k:
            return i - k + 1
    return None


def detect_shift(baseline_att: Sequence[tuple], eval_att: Sequence[tuple], eval_dates: Sequence[str],
                 node: int, z_threshold: float = 2.0, min_consecutive: int = 2) -> ShiftResult:
    """baseline_att / eval_att: per-day (edge_index_local, alpha) for one snapshot each."""
    base = [node_attention_stats(e, a, node) for e, a in baseline_att]
    ev = [node_attention_stats(e, a, node) for e, a in eval_att]
    arr = lambda xs, f: np.array([getattr(s, f) for s in xs], dtype=float)  # noqa: E731
    z_max = _z(arr(ev, "max_weight"), arr(base, "max_weight"))
    z_ent = _z(-arr(ev, "entropy"), -arr(base, "entropy"))          # falling entropy -> positive z
    z_share = _z(arr(ev, "neighbor_share"), arr(base, "neighbor_share"))
    few_parents = np.median(arr(base, "n_parents")) < 2 if base else True
    if few_parents:
        rule, flags = "neighbor_share", np.abs(z_share) >= z_threshold
    else:
        rule, flags = "concentration", (z_max >= z_threshold) & (z_ent >= z_threshold)
    return ShiftResult(node, list(eval_dates), ev, z_max, z_ent, z_share, rule, flags,
                       first_persistent(flags, min_consecutive))
