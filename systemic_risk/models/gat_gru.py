"""
systemic_risk/models/gat_gru.py
===============================
Hybrid spatiotemporal GNN: Graph Attention Network (spatial) + GRU
(temporal), with Monte Carlo Dropout for predictive distributions.

    for every snapshot l in the look-back window:
        h_l = GAT(x_l, E_l) + W_skip x_l              # spatial: who is exposed to whom, today
    r = GRU(h_1, ..., h_L)                              # temporal: each bank's risk trajectory
    logit = MLP(r)                                      # P(distress within the horizon)

Why these components
--------------------
* GAT (Velickovic et al., 2018, ICLR). Unlike a GCN, which averages all
  neighbours uniformly, attention learns a separate weight alpha_{i->j}
  for every edge on every day. Read on Granger-causal edges, alpha_{i->j}
  is the model's estimate of how strongly stress at bank i currently
  feeds into bank j. These weights are what the attention-shift detector
  (evaluation/attention_shift.py) monitors.
* GRU (Cho et al., 2014). Distress builds up over time: capital eroding
  for weeks is worse than one bad print. A gated recurrent memory
  carries each bank's state across the window, so contagion that started
  spreading days ago still shapes today's score. The GRU weights are
  shared across banks, so it learns one transferable pattern of "build-up
  to distress" from the few crisis episodes available.
* Residual input path (W_skip x_l). A bank with no Granger-causal parents
  in a given month must still be scored on its own fundamentals. The skip
  connection guarantees that its own features always reach the GRU.
* Monte Carlo Dropout (Gal & Ghahramani, 2016, ICML). Keeping dropout
  active at inference and averaging P stochastic passes approximates
  Bayesian model averaging. The spread of the P predictions measures the
  model's epistemic uncertainty. A wide interval means the bank's current
  profile is unlike the training history, which is itself a reason for
  supervisory attention.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from systemic_risk.config import ModelConfig


class SpatioTemporalGNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.in_channels <= 0:
            raise ValueError("ModelConfig.in_channels must be set to the number of input features.")
        self.cfg = cfg
        self.input_dropout = nn.Dropout(cfg.dropout)

        # Stacked GAT layers. Hidden layers use multi-head attention with
        # concatenation (different heads can specialise in different
        # transmission channels); the last layer averages a single head so
        # the attention we monitor is one weight per edge.
        self.convs = nn.ModuleList()
        in_dim = cfg.in_channels
        for k in range(cfg.gat_layers):
            last = k == cfg.gat_layers - 1
            heads = 1 if last else cfg.gat_heads
            self.convs.append(GATConv(in_dim, cfg.gat_hidden, heads=heads, concat=not last,
                                      dropout=cfg.dropout, add_self_loops=True))
            in_dim = cfg.gat_hidden * (1 if last else heads)
        self.spatial_dim = in_dim
        self.skip = nn.Linear(cfg.in_channels, self.spatial_dim)

        self.gru = nn.GRU(self.spatial_dim, cfg.gru_hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(cfg.gru_hidden, cfg.mlp_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False,
                last_edge_slice: Optional[List[tuple]] = None):
        """
        x          : [B, L, N, F]  feature windows
        edge_index : [2, E]        disjoint-union edges over B*L*N nodes (graph/snapshots.py)
        Returns logits [B, N] and, if requested, first-layer attention on each
        window's LAST snapshot as a list of (edge_index_local [2, e], alpha [e, heads]).
        """
        b, l, n, f = x.shape
        h0 = x.reshape(b * l * n, f)
        h = self.input_dropout(h0)
        first_attention = None
        for k, conv in enumerate(self.convs):
            if return_attention and k == 0:
                h, (ei, alpha) = conv(h, edge_index, return_attention_weights=True)
                first_attention = (ei, alpha)
            else:
                h = conv(h, edge_index)
            h = F.elu(h)
        h = h + self.skip(h0)

        # [B*L*N, D] -> [B*N, L, D]: one temporal sequence per (window, bank).
        h = h.view(b, l, n, -1).permute(0, 2, 1, 3).reshape(b * n, l, -1)
        out, _ = self.gru(h)
        logits = self.head(out[:, -1]).view(b, n)

        if not return_attention:
            return logits, None
        return logits, self._split_last_snapshot_attention(first_attention, b, l, n)

    @staticmethod
    def _split_last_snapshot_attention(attention, b: int, l: int, n: int):
        """Attention (incl. self-loops) on each window's last snapshot, in local node ids 0..N-1."""
        ei, alpha = attention
        per_window = []
        for k in range(b):
            lo = (k * l + l - 1) * n
            sel = (ei[1] >= lo) & (ei[1] < lo + n)
            per_window.append(((ei[:, sel] - lo).detach().cpu(), alpha[sel].detach().cpu()))
        return per_window

    def enable_mc_dropout(self) -> None:
        """Monte Carlo Dropout: keep every dropout (input, GAT attention, head) stochastic.

        The model has no BatchNorm or other mode-dependent layer apart from
        dropout, so train() switches on exactly the dropout masks we want to
        sample. Gradients are still disabled by the caller (torch.no_grad).
        """
        self.train()


class MCDropoutPredictor:
    """P stochastic forward passes -> predictive mean, std and central interval per bank."""

    def __init__(self, model: SpatioTemporalGNN, passes: Optional[int] = None):
        self.model = model
        self.passes = passes or model.cfg.mc_passes

    @torch.no_grad()
    def sample(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """[P, B, N] sampled distress probabilities."""
        was_training = self.model.training
        self.model.enable_mc_dropout()
        draws = [torch.sigmoid(self.model(x, edge_index)[0]) for _ in range(self.passes)]
        self.model.train(was_training)
        return torch.stack(draws)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, edge_index: torch.Tensor, ci: float = 0.90) -> dict:
        s = self.sample(x, edge_index)
        lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
        return {
            "mean": s.mean(0), "std": s.std(0),
            "lower": torch.quantile(s, lo_q, dim=0), "upper": torch.quantile(s, hi_q, dim=0),
            "ci": ci, "samples": s,
        }
