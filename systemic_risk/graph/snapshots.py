"""
systemic_risk/graph/snapshots.py
================================
Dynamic graph snapshots and mini-batching.

A *snapshot* is the interbank graph as it existed at one time step:
  * nodes = banks that are active (listed, not yet failed) at that step;
  * edges = the Granger-causal edges of the graph period covering that
    step (re-estimated monthly from trailing data only), restricted to
    active endpoints.
The node set and the edge set therefore both change over time: banks enter
on listing and leave on failure or delisting, and transmission channels
appear and disappear as lead-lag relations change.

A training example is a *window*: the last `L` snapshots ending at step t,
with the label y[:, t]. Every time step inside the window uses its OWN
snapshot, so a window that straddles a graph update sees the update.

For speed, a mini-batch of B windows is turned into a single disjoint-union
graph of B*L*N nodes, letting PyTorch Geometric run one GATConv call per
layer for the whole batch instead of B*L small calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from systemic_risk.features.granger import GraphPeriod


class SnapshotGraphs:
    """Per-time-step edge lists derived from dynamic Granger graph periods + node activity."""

    def __init__(self, periods: Sequence[GraphPeriod], active: np.ndarray):
        self.active = active
        self.n_nodes = active.shape[0]
        self._period_of = np.zeros(active.shape[1], dtype=np.int64)
        self._period_edges: List[np.ndarray] = []
        for k, p in enumerate(periods):
            self._period_of[p.start:p.end] = k
            src, dst = np.nonzero(p.adjacency)
            self._period_edges.append(np.stack([src, dst]).astype(np.int64))
        self._cache: Dict[int, np.ndarray] = {}

    def edges_at(self, t: int) -> np.ndarray:
        """[2, E] directed edges (source -> target) valid at step t, both endpoints active."""
        if t not in self._cache:
            e = self._period_edges[self._period_of[t]] if self._period_edges else np.zeros((2, 0), np.int64)
            keep = self.active[e[0], t] & self.active[e[1], t]
            self._cache[t] = e[:, keep]
        return self._cache[t]

    def n_edges_at(self, t: int) -> int:
        return self.edges_at(t).shape[1]


@dataclass
class Batch:
    x: torch.Tensor            # [B, L, N, F]
    edge_index: torch.Tensor   # [2, E_total] over the B*L*N disjoint-union nodes
    y: torch.Tensor            # [B, N] float labels at each window's last step
    mask: torch.Tensor         # [B, N] bool, which labels count (active + label known)
    t: torch.Tensor            # [B] window end indices
    last_edge_slice: List[tuple]  # per window, (start, stop) columns of edge_index for its LAST snapshot

    def to(self, device: str) -> "Batch":
        return Batch(self.x.to(device, non_blocking=True), self.edge_index.to(device, non_blocking=True),
                     self.y.to(device), self.mask.to(device), self.t, self.last_edge_slice)


def make_batch(x_all: np.ndarray, labels: np.ndarray, label_mask: np.ndarray, graphs: SnapshotGraphs,
               ends: Sequence[int], seq_len: int) -> Batch:
    """Assemble windows ending at `ends` into one disjoint-union batch."""
    n = x_all.shape[0]
    xs, edges, last_slices = [], [], []
    e_count = 0
    for b, t in enumerate(ends):
        lo = t - seq_len + 1
        xs.append(x_all[:, lo:t + 1].transpose(1, 0, 2))            # [L, N, F]
        for l in range(seq_len):
            e = graphs.edges_at(lo + l)
            offset = (b * seq_len + l) * n
            edges.append(e + offset)
            if l == seq_len - 1:
                last_slices.append((e_count, e_count + e.shape[1]))
            e_count += e.shape[1]
    edge_index = np.concatenate(edges, axis=1) if edges else np.zeros((2, 0), np.int64)
    ends_arr = np.asarray(ends)
    return Batch(
        x=torch.from_numpy(np.stack(xs)),
        edge_index=torch.from_numpy(edge_index),
        y=torch.from_numpy(labels[:, ends_arr].T.astype(np.float32)),
        mask=torch.from_numpy(label_mask[:, ends_arr].T.copy()),
        t=torch.from_numpy(ends_arr),
        last_edge_slice=last_slices,
    )


def window_ends(lo: int, hi: int, seq_len: int, stride: int = 1) -> List[int]:
    """Valid window end indices t in [lo, hi) with a full look-back of seq_len steps."""
    start = max(lo, seq_len - 1)
    return list(range(start, hi, stride))


def iterate_batches(ends: Sequence[int], batch_size: int, rng: np.random.Generator = None):
    order = np.array(ends)
    if rng is not None:
        order = order[rng.permutation(len(order))]
    for k in range(0, len(order), batch_size):
        yield order[k:k + batch_size].tolist()
