"""
systemic_risk/training/trainer.py
=================================
Training and inference for the spatiotemporal GNN.

Training details
----------------
* Loss: binary cross-entropy on bank-days whose label is known (inactive
  banks and unobserved horizons are masked out), with the positive class
  up-weighted by the inverse class frequency of the training slice
  (capped). Distress is rare, so unweighted BCE would reward predicting
  "no distress" everywhere.
* Optimiser: AdamW with gradient clipping, mini-batches of
  `batch_windows` windows, each a disjoint-union graph (graph/snapshots.py).
* Model selection: early stopping on VALIDATION average precision
  (AUPRC), which is the appropriate ranking metric under heavy class
  imbalance. Test data is never touched here.

Inference
---------
`predict` returns the Monte Carlo Dropout predictive mean (and std) for
every requested window end. The MC mean is the model's point forecast
throughout the evaluation, so every reported AUC comes from the Bayesian
predictive distribution rather than from a single deterministic pass.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from systemic_risk.config import ModelConfig, TrainConfig
from systemic_risk.graph.snapshots import SnapshotGraphs, iterate_batches, make_batch
from systemic_risk.models.gat_gru import MCDropoutPredictor, SpatioTemporalGNN


@dataclass
class TrainResult:
    model: SpatioTemporalGNN
    best_epoch: int
    best_val_auprc: float
    history: List[dict] = field(default_factory=list)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pos_weight(labels: np.ndarray, label_mask: np.ndarray, ends: Sequence[int], cap: float) -> float:
    y = labels[:, ends][label_mask[:, ends]]
    pos = float(y.sum())
    neg = float(y.size - pos)
    return float(min(neg / pos, cap)) if pos > 0 else cap


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    m = mask.float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def _ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if y.size == 0 or len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))}


def train_gnn(x_all: np.ndarray, labels: np.ndarray, label_mask: np.ndarray, graphs: SnapshotGraphs,
              train_ends: Sequence[int], val_ends: Sequence[int], model_cfg: ModelConfig,
              train_cfg: TrainConfig, verbose: bool = True, log_prefix: str = "") -> TrainResult:
    set_seed(train_cfg.seed)
    device = train_cfg.device
    model = SpatioTemporalGNN(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    pw = torch.tensor(_pos_weight(labels, label_mask, train_ends, train_cfg.max_pos_weight), device=device)
    rng = np.random.default_rng(train_cfg.seed)
    seq = train_cfg.sequence_length
    train_ends = list(train_ends)[:: max(1, train_cfg.train_stride)]

    best_state, best_epoch, best_score, patience, history = None, -1, -np.inf, 0, []
    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for ends in iterate_batches(train_ends, train_cfg.batch_windows, rng):
            batch = make_batch(x_all, labels, label_mask, graphs, ends, seq).to(device)
            if not batch.mask.any():
                continue
            logits, _ = model(batch.x, batch.edge_index)
            loss = masked_bce(logits, batch.y, batch.mask, pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            opt.step()
            losses.append(loss.item())

        # Deterministic (dropout off) validation pass for model selection; MC
        # sampling is reserved for the final predictions.
        val_p, _ = predict(model, x_all, labels, label_mask, graphs, val_ends, seq, device, mc_passes=0)
        yv, pv = _flatten(labels, label_mask, val_ends, val_p)
        m = _ranking_metrics(yv, pv)
        score = m["auprc"] if np.isfinite(m["auprc"]) else -np.mean(losses or [np.inf])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses or [np.nan])), **{f"val_{k}": v for k, v in m.items()}})
        if verbose:
            print(f"    {log_prefix}epoch {epoch:02d} loss={history[-1]['train_loss']:.4f} "
                  f"val_auroc={m['auroc']:.3f} val_auprc={m['auprc']:.3f} ({time.time() - t0:.1f}s)")
        if score > best_score + 1e-4:
            best_score, best_epoch, patience = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience += 1
            if patience >= train_cfg.early_stopping_patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model=model, best_epoch=best_epoch, best_val_auprc=float(best_score), history=history)


@torch.no_grad()
def predict(model: SpatioTemporalGNN, x_all, labels, label_mask, graphs, ends: Sequence[int], seq_len: int,
            device: str, mc_passes: int = 50, batch_windows: int = 64):
    """Returns (mean [len(ends), N], std [len(ends), N]); mc_passes=0 -> single deterministic pass."""
    model.eval()
    means, stds = [], []
    predictor = MCDropoutPredictor(model, passes=mc_passes) if mc_passes > 0 else None
    for k in range(0, len(ends), batch_windows):
        chunk = list(ends[k:k + batch_windows])
        batch = make_batch(x_all, labels, label_mask, graphs, chunk, seq_len).to(device)
        if predictor is None:
            p = torch.sigmoid(model(batch.x, batch.edge_index)[0])
            means.append(p.cpu().numpy())
            stds.append(np.zeros_like(means[-1]))
        else:
            s = predictor.sample(batch.x, batch.edge_index)
            means.append(s.mean(0).cpu().numpy())
            stds.append(s.std(0).cpu().numpy())
    model.eval()
    if not means:
        n = x_all.shape[0]
        return np.zeros((0, n)), np.zeros((0, n))
    return np.concatenate(means), np.concatenate(stds)


@torch.no_grad()
def attention_at(model: SpatioTemporalGNN, x_all, labels, label_mask, graphs, ends: Sequence[int],
                 seq_len: int, device: str, batch_windows: int = 64):
    """First-layer GAT attention on the last snapshot of each window (deterministic pass)."""
    model.eval()
    out = []
    for k in range(0, len(ends), batch_windows):
        chunk = list(ends[k:k + batch_windows])
        batch = make_batch(x_all, labels, label_mask, graphs, chunk, seq_len).to(device)
        _, att = model(batch.x, batch.edge_index, return_attention=True)
        out.extend(att)
    return out


def _flatten(labels, label_mask, ends, probs):
    """Pooled (label, prob) vectors over known-label bank-days of the given windows."""
    ends = np.asarray(ends)
    if ends.size == 0:
        return np.zeros(0), np.zeros(0)
    y = labels[:, ends].T
    m = label_mask[:, ends].T
    return y[m].astype(np.float64), probs[m]
