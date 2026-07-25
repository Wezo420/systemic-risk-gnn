"""
utils/graph_utils.py
=====================
Bridges the numpy feature windows produced by `data/feature_pyramid.py`
and the Granger-causal adjacency from `utils/causal_discovery.py` into
PyTorch Geometric `Data` objects consumed by `models/gat_gru.py`.

Two modes:
  * STATIC (the original default): one fixed causal skeleton
    (edge_index) shared across every window in a fold.
  * DYNAMIC (`build_dynamic_edge_indices` / `edge_index_for_day`): a
    SEQUENCE of causal skeletons, one per period, each computed from
    only the trailing history available as of that period -- so the
    graph a given window sees genuinely changes over time, not just
    the GAT's attention weights layered on top of a fixed graph.
    `GraphSnapshot.edge_index` is already a per-snapshot field, so no
    model changes are needed to support this: `models/gat_gru.py`
    already takes edge_index as a per-call argument.

Either way, causal discovery defines WHERE information can flow,
GAT+GRU learn WHEN and HOW STRONGLY it does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from utils.causal_discovery import adjacency_to_edge_index, DynamicPeriod


@dataclass
class GraphSnapshot:
    """
    One training example: a sequence of node feature vectors over
    `sequence_length` days for every node, the shared edge_index, and
    the binary distress label for every node at the final day of the
    window (i.e. the model's prediction target).
    """
    x_seq: torch.Tensor       # [T_seq, N, F]
    edge_index: torch.Tensor    # [2, E]
    y: torch.Tensor             # [N] binary labels
    end_date_idx: int             # absolute time index this window ends on


def build_edge_index(adjacency: np.ndarray, device: str = "cpu") -> torch.Tensor:
    edge_index_np = adjacency_to_edge_index(adjacency)
    return torch.tensor(edge_index_np, dtype=torch.long, device=device)


def build_dynamic_edge_indices(periods: List[DynamicPeriod], device: str = "cpu") -> List[Tuple[int, int, torch.Tensor]]:
    """
    Converts a list of `DynamicPeriod` (from
    `GrangerCausalityDiscovery.discover_dynamic`) into a list of
    (period_start, period_end, edge_index) ready to assign per-window.
    Self-loops are added to every period's graph for the same reason as
    the static path (see `ensure_self_loops`): a node's own trailing
    state is always relevant to its own forward prediction, even in
    periods where it has no significant causal parents.
    """
    out = []
    for p in periods:
        adjacency = ensure_self_loops(p.adjacency)
        out.append((p.period_start, p.period_end, build_edge_index(adjacency, device=device)))
    return out


def edge_index_for_day(day_idx: int, dynamic_edges: List[Tuple[int, int, torch.Tensor]]) -> torch.Tensor:
    """
    Looks up which period's graph is in effect for a given absolute day
    index. Falls back to the most recently computed graph for any day
    past the last period (e.g. the final few days of a series that
    don't fill out a whole recompute_stride), which mirrors how a real
    deployed system would keep using its last-computed graph until the
    next scheduled recomputation.
    """
    for start, end, edge_index in dynamic_edges:
        if start <= day_idx < end:
            return edge_index
    return dynamic_edges[-1][2]


def ensure_self_loops(adjacency: np.ndarray) -> np.ndarray:
    """
    Adds self-loops to the adjacency matrix. Financial intuition: a
    bank's own trailing risk state is always relevant to its own
    forward risk (autoregressive component), so every node must be
    able to attend to itself even where Granger causality found no
    OTHER significant edges pointing at it (isolated nodes would
    otherwise receive zero messages in the GAT layer).
    """
    n = adjacency.shape[0]
    return np.clip(adjacency + np.eye(n, dtype=adjacency.dtype), 0, 1)


def windows_to_snapshots(
    x_windows: np.ndarray,
    y_windows: np.ndarray,
    end_indices: np.ndarray,
    edge_index: torch.Tensor,
    device: str = "cpu",
) -> List[GraphSnapshot]:
    """
    Converts the numpy arrays from `make_sequence_windows` into a list
    of `GraphSnapshot`s ready for the training loop. Kept as a plain
    Python list (rather than a PyG DataLoader/Batch) because each
    "example" here is a whole temporal sequence for the WHOLE graph at
    once (the GRU needs the full sequence, and the GAT needs the full
    graph) -- there is no meaningful notion of batching multiple graphs
    together the way there is in standard graph classification, so a
    simple list + manual loop in train.py is clearer than forcing this
    through PyG's Batch machinery.
    """
    num_windows = x_windows.shape[0]
    snapshots = []
    for w in range(num_windows):
        # x_windows[w]: [N, T_seq, F] -> transpose to [T_seq, N, F] since
        # the GRU branch iterates over the time dimension first.
        x_seq = torch.tensor(x_windows[w], dtype=torch.float32, device=device).permute(1, 0, 2)
        y = torch.tensor(y_windows[w], dtype=torch.float32, device=device)
        snapshots.append(GraphSnapshot(
            x_seq=x_seq, edge_index=edge_index, y=y, end_date_idx=int(end_indices[w]),
        ))
    return snapshots


def windows_to_dynamic_snapshots(
    x_windows: np.ndarray,
    y_windows: np.ndarray,
    end_indices: np.ndarray,
    dynamic_edges: List[Tuple[int, int, torch.Tensor]],
    device: str = "cpu",
) -> List[GraphSnapshot]:
    """
    Same as `windows_to_snapshots`, except each window is assigned
    WHICHEVER period's causal graph was in effect as of that window's
    end date (via `edge_index_for_day`), rather than one shared graph
    for every window. This is the function that actually makes the
    graph "dynamic, per-window" rather than dynamic-only-in-attention:
    two windows ending a year apart can, and typically will, carry
    genuinely different edge_index tensors into the GAT.
    """
    num_windows = x_windows.shape[0]
    snapshots = []
    for w in range(num_windows):
        x_seq = torch.tensor(x_windows[w], dtype=torch.float32, device=device).permute(1, 0, 2)
        y = torch.tensor(y_windows[w], dtype=torch.float32, device=device)
        end_day = int(end_indices[w])
        edge_index = edge_index_for_day(end_day, dynamic_edges)
        snapshots.append(GraphSnapshot(
            x_seq=x_seq, edge_index=edge_index, y=y, end_date_idx=end_day,
        ))
    return snapshots


def snapshot_to_pyg_data(snapshot: GraphSnapshot, timestep: int) -> Data:
    """
    Extracts a single-timestep PyG `Data` object from a snapshot, used
    when you need to run a single GAT forward pass in isolation (e.g.
    for the XAI module's attention-weight extraction on the final day
    of a window, the day the prediction is actually made for).
    """
    x_t = snapshot.x_seq[timestep]  # [N, F]
    return Data(x=x_t, edge_index=snapshot.edge_index, y=snapshot.y)


def top_attention_subgraph(
    edge_index: torch.Tensor,
    attention_weights: torch.Tensor,
    target_node: int,
    top_k: int = 5,
) -> List[dict]:
    """
    Given GAT attention weights (as returned by PyG's `GATConv(...,
    return_attention_weights=True)`) and a target node of interest,
    returns the top-k incoming neighbors ranked by attention weight --
    i.e. the neighbors the model itself judged most relevant to that
    node's risk prediction. This is exactly the subgraph the XAI module
    (`models/groq_xai_agent.py`) routes back through Groq to explain
    *why* an institution is flagged.

    Financial intuition for using attention this way: the GAT attention
    coefficient alpha_{i->j} is trained to be large precisely when
    node i's message meaningfully changes node j's representation --
    in a contagion-modeling context that is a data-driven proxy for
    "how much of j's current risk state is being explained by stress
    flowing in from i", which is the quantity a human regulator
    actually wants surfaced.
    """
    src, dst = edge_index[0], edge_index[1]
    mask = dst == target_node
    incoming_src = src[mask]
    incoming_weights = attention_weights[mask]

    if incoming_weights.numel() == 0:
        return []

    # attention_weights from multi-head GATConv is [E, heads]; average
    # across heads for a single interpretable scalar per edge.
    if incoming_weights.dim() > 1:
        incoming_weights = incoming_weights.mean(dim=-1)

    k = min(top_k, incoming_weights.numel())
    top_vals, top_idx = torch.topk(incoming_weights, k)
    neighbors = incoming_src[top_idx]

    return [
        {"neighbor_node": int(neighbors[i].item()), "attention_weight": float(top_vals[i].item())}
        for i in range(k)
    ]


def adjacency_to_networkx(adjacency: np.ndarray, labels: Optional[List[str]] = None) -> nx.DiGraph:
    """
    Utility for visualization / debugging: converts the causal
    adjacency matrix into a NetworkX DiGraph with human-readable node
    labels (tickers) instead of raw indices.
    """
    g = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
    if labels is not None:
        mapping = {i: labels[i] for i in range(len(labels))}
        g = nx.relabel_nodes(g, mapping)
    return g
