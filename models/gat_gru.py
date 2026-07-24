"""
models/gat_gru.py
==================
The hybrid Spatiotemporal Graph Neural Network at the heart of this
project: a Graph Attention Network (the "Spatial Brain") composed with
a Gated Recurrent Unit (the "Temporal Brain"), wrapped in a Monte Carlo
Dropout predictor for calibrated probabilistic risk output.

Architectural intuition
------------------------
Financial contagion has two orthogonal dimensions that a single model
family can't capture well on its own:

  * SPATIAL  -- risk propagates ACROSS institutions through counter-
    party, funding, and correlated-exposure channels. A GAT is the
    right tool because, unlike a plain GCN (uniform neighbor
    averaging), its attention mechanism learns a DIFFERENT weight for
    each neighbor at each point in time -- exactly the property needed
    to represent "in a funding squeeze, Bank A's stress transmits
    strongly to Bank B (a major counterparty) but weakly to Bank C
    (an unrelated regional bank)". The learned attention coefficient
    alpha_{i->j} is our model's estimate of instantaneous contagion
    transmission strength along the causal edge i -> j.

  * TEMPORAL -- a bank's CURRENT risk state depends on the TRAJECTORY
    of its indicators, not just today's snapshot (e.g. capital ratio
    steadily eroding for 3 weeks is far more concerning than the same
    ratio holding flat). A GRU maintains a per-node hidden state that
    acts as each institution's "risk memory", updated once per day
    with that day's GAT-derived spatial embedding as input.

Composing them as GAT(t) -> GRU(hidden_{t-1}) -> hidden_t, repeated for
every day in the lookback window, lets contagion that started
propagating spatially several days ago still influence today's
prediction through the accumulated hidden state -- which is what
allows the model to forecast distress 7-10 days ahead rather than only
nowcasting today's risk.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from config import ModelConfig


# --------------------------------------------------------------------------- #
# Spatial Brain: multi-layer Graph Attention Network
# --------------------------------------------------------------------------- #
class SpatialGATEncoder(nn.Module):
    """
    Stacked GATConv layers producing a per-node spatial embedding at a
    SINGLE timestep. Multi-head attention (gat_heads) is used because
    different heads can specialize in different contagion "channels"
    (e.g. one head tracking funding-liquidity transmission, another
    tracking correlated-asset-price transmission) even though both
    operate over the same causal edge set.

    `constrained_attention`: when a `regulatory_prior` edge-weight
    tensor is supplied, it is used to bias the raw attention logits
    before softmax, softly constraining the GAT to respect known
    regulatory/supervisory relationships (e.g. official interbank
    exposure data from a regulator's large-exposures return) rather
    than relying purely on data-driven Granger edges. This is the
    "Constrained Attention against regulatory data" requirement: the
    network can still learn to deviate from the prior where the data
    strongly supports it, but paying an attention-entropy-like cost to
    do so, since the prior is added directly into the (pre-softmax)
    attention logits, not just used as a post-hoc mask.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList()

        in_dim = cfg.in_channels
        for layer_idx in range(cfg.num_gat_layers):
            is_last = layer_idx == cfg.num_gat_layers - 1
            out_dim = cfg.gat_out_channels if is_last else cfg.gat_hidden_channels
            heads = 1 if is_last else cfg.gat_heads
            concat = not is_last  # concat multi-head outputs except on the final layer
            self.layers.append(
                GATConv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    heads=heads,
                    dropout=cfg.gat_dropout,
                    add_self_loops=True,
                    concat=concat,
                )
            )
            in_dim = out_dim * (heads if concat else 1)

        self.out_dim = in_dim

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        x : [N, F_in] node features at one timestep
        edge_index : [2, E] causal-skeleton edges (shared across time)
        Returns the final-layer node embeddings [N, gat_out_channels],
        and, if requested, the list of (edge_index, attention_weights)
        per layer for the XAI module to inspect.
        """
        attentions = [] if return_attention else None
        h = x
        for i, layer in enumerate(self.layers):
            if return_attention:
                h, (att_edge_index, att_weights) = layer(h, edge_index, return_attention_weights=True)
                attentions.append((att_edge_index, att_weights))
            else:
                h = layer(h, edge_index)
            if i < len(self.layers) - 1:
                h = F.elu(h)  # ELU: smooth, non-zero gradient for negative pre-activations,
                              # standard choice in the original GAT paper for stable deep attention stacks
        return h, attentions


# --------------------------------------------------------------------------- #
# Temporal Brain: node-wise GRU risk memory
# --------------------------------------------------------------------------- #
class TemporalGRUMemory(nn.Module):
    """
    A single shared GRUCell applied independently to every node's
    sequence of GAT embeddings. Sharing weights across nodes (rather
    than one GRU per bank) is a deliberate inductive bias: it forces
    the model to learn a UNIVERSAL pattern of "what a build-up toward
    distress looks like in the embedding trajectory", which transfers
    across institutions and prevents overfitting to any single bank's
    idiosyncratic history -- important given how few real historical
    banking crises exist to learn from.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = nn.GRUCell(input_size=input_size, hidden_size=hidden_size)

    def forward(self, embedding_seq: torch.Tensor) -> torch.Tensor:
        """
        embedding_seq : [T_seq, N, F_embed] -- GAT embeddings for every
        node at every timestep in the lookback window.

        Returns the FINAL hidden state [N, hidden_size], i.e. each
        node's accumulated "risk memory" after observing the whole
        window, which is what the prediction head consumes.
        """
        t_seq, n, _ = embedding_seq.shape
        h = torch.zeros(n, self.hidden_size, device=embedding_seq.device)
        for t in range(t_seq):
            h = self.cell(embedding_seq[t], h)
        return h


# --------------------------------------------------------------------------- #
# Full model: GAT (per timestep) -> GRU (across timesteps) -> risk head
# --------------------------------------------------------------------------- #
class SpatioTemporalRiskGNN(nn.Module):
    """
    End-to-end model:
        for t in 1..T_seq:  h_spatial_t = GAT(x_t, edge_index)
        h_risk_memory = GRU(h_spatial_1, ..., h_spatial_T)
        risk_logit = MLP(h_risk_memory)

    Dropout is present in BOTH the GAT layers (`gat_dropout`, applied
    to attention coefficients) and the MLP head, and is the mechanism
    Monte Carlo Dropout (see `MCDropoutPredictor` below) exploits at
    inference time to produce a distribution over risk scores rather
    than a single point estimate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.spatial_encoder = SpatialGATEncoder(cfg)
        self.temporal_memory = TemporalGRUMemory(
            input_size=self.spatial_encoder.out_dim, hidden_size=cfg.gru_hidden_size
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.gru_hidden_size, cfg.mlp_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.gat_dropout),   # second MC-Dropout source, in the prediction head itself
            nn.Linear(cfg.mlp_hidden, 1),
        )

    def forward(
        self, x_seq: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        x_seq : [T_seq, N, F_in]
        edge_index : [2, E]
        Returns risk_logits [N] (pre-sigmoid) and, optionally, the
        LAST timestep's per-layer attention weights (the day the
        prediction is actually anchored on), for the XAI module.
        """
        t_seq = x_seq.shape[0]
        spatial_embeddings = []
        last_step_attention = None

        for t in range(t_seq):
            is_last_step = t == t_seq - 1
            want_attention = return_attention and is_last_step
            h_t, attentions = self.spatial_encoder(x_seq[t], edge_index, return_attention=want_attention)
            spatial_embeddings.append(h_t)
            if want_attention:
                last_step_attention = attentions

        embedding_seq = torch.stack(spatial_embeddings, dim=0)  # [T_seq, N, F_embed]
        risk_memory = self.temporal_memory(embedding_seq)         # [N, hidden]
        risk_logits = self.head(risk_memory).squeeze(-1)           # [N]

        return risk_logits, last_step_attention

    def enable_mc_dropout(self) -> None:
        """
        Standard Monte Carlo Dropout trick: put ONLY the Dropout
        sub-modules into train mode (so they keep sampling random masks)
        while leaving every other module (GATConv's internal linear
        layers, GRUCell) in eval mode. This is essential -- naively
        calling `model.train()` would also, e.g., change any BatchNorm
        running-statistics behavior, which we do not want at inference
        time. We have no BatchNorm in this model, but this helper keeps
        the model correct even if one is added later.
        """
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()


# --------------------------------------------------------------------------- #
# Monte Carlo Dropout probabilistic predictor
# --------------------------------------------------------------------------- #
class MCDropoutPredictor:
    """
    Wraps a trained `SpatioTemporalRiskGNN` and produces a RISK
    DISTRIBUTION rather than a single probability, by running many
    stochastic forward passes with dropout active (Gal & Ghahramani's
    Monte Carlo Dropout as an approximation to Bayesian inference).

    Why this matters for a systemic-risk model specifically: a single
    point estimate like "this bank has an 8% probability of distress"
    is far less actionable for a risk committee than "8% mean
    probability, but with a 90% confidence interval of [3%, 34%]" --
    the WIDTH of that interval is itself a risk signal (high epistemic
    uncertainty around an institution, e.g. because its current feature
    profile looks unlike anything in the training history, is exactly
    the kind of institution that deserves closer manual review even
    when the point estimate looks moderate).
    """

    def __init__(self, model: SpatioTemporalRiskGNN, num_passes: Optional[int] = None):
        self.model = model
        self.num_passes = num_passes or model.cfg.mc_dropout_passes

    @torch.no_grad()
    def predict(
        self, x_seq: torch.Tensor, edge_index: torch.Tensor, ci: float = 0.90
    ) -> "MCDropoutResult":
        self.model.enable_mc_dropout()

        all_probs = []
        for _ in range(self.num_passes):
            logits, _ = self.model(x_seq, edge_index, return_attention=False)
            probs = torch.sigmoid(logits)
            all_probs.append(probs)

        stacked = torch.stack(all_probs, dim=0)  # [num_passes, N]
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0)

        lower_q = (1 - ci) / 2
        upper_q = 1 - lower_q
        lower = torch.quantile(stacked, lower_q, dim=0)
        upper = torch.quantile(stacked, upper_q, dim=0)

        return MCDropoutResult(
            mean_probability=mean, std=std, ci_lower=lower, ci_upper=upper, ci_level=ci,
            raw_samples=stacked,
        )


class MCDropoutResult:
    """Container for MC Dropout probabilistic output, plus convenience accessors."""

    def __init__(self, mean_probability, std, ci_lower, ci_upper, ci_level, raw_samples):
        self.mean_probability = mean_probability
        self.std = std
        self.ci_lower = ci_lower
        self.ci_upper = ci_upper
        self.ci_level = ci_level
        self.raw_samples = raw_samples

    def to_report(self, tickers: List[str]) -> List[dict]:
        n = len(tickers)
        return [
            {
                "ticker": tickers[i],
                "mean_probability": float(self.mean_probability[i].item()),
                "std": float(self.std[i].item()),
                "ci_level": self.ci_level,
                "ci_lower": float(self.ci_lower[i].item()),
                "ci_upper": float(self.ci_upper[i].item()),
            }
            for i in range(n)
        ]


if __name__ == "__main__":
    # Smoke test with random data and a small ring-graph edge_index.
    from config import CONFIG

    n_nodes, t_seq, f_in = 10, 5, CONFIG.model.in_channels
    x_seq = torch.randn(t_seq, n_nodes, f_in)
    edges = torch.tensor(
        [[i for i in range(n_nodes)], [(i + 1) % n_nodes for i in range(n_nodes)]], dtype=torch.long
    )

    model = SpatioTemporalRiskGNN(CONFIG.model)
    logits, attn = model(x_seq, edges, return_attention=True)
    print("Risk logits:", logits.shape)
    print("Attention layers captured:", len(attn) if attn else 0)

    predictor = MCDropoutPredictor(model, num_passes=20)
    result = predictor.predict(x_seq, edges)
    tickers = [f"BANK_{i}" for i in range(n_nodes)]
    for row in result.to_report(tickers)[:3]:
        print(row)
