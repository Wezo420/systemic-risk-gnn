"""
train.py
========
End-to-end training entry point:

    1. Load (or synthesize) the raw multi-layer data panel.
    2. Optionally enrich it with the Alternative/NLP layer via
       FinBERT + Groq (skipped by default -- see `--use-nlp`, since it
       requires network calls / a GROQ_API_KEY and is slow to run over
       a full historical panel; the model trains fine on the three
       hard-data layers alone for experimentation).
    3. Assemble + normalize the Feature Pyramid (fit strictly on the
       training slice to avoid lookahead leakage).
    4. Run Granger causality discovery on the training slice only, to
       build the causal skeleton (edge_index) the GAT operates on.
    5. Window the normalized features into GRU-ready sequences.
    6. Train the SpatioTemporalRiskGNN with a class-imbalance-aware
       BCE loss and early stopping on validation AUPRC (average
       precision is far more informative than accuracy/AUROC for the
       rare-event, highly-imbalanced distress label used here).
    7. Evaluate on the held-out chronological test split using Monte
       Carlo Dropout to report calibrated probabilities + confidence
       intervals, not just point predictions.

Usage
-----
    python train.py                      # quick run on synthetic data
    python train.py --epochs 50 --use-nlp
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from config import CONFIG
from data.data_loader import load_panel, chronological_split
from data.feature_pyramid import FeaturePyramidBuilder, make_sequence_windows
from models.gat_gru import SpatioTemporalRiskGNN, MCDropoutPredictor
from utils.causal_discovery import GrangerCausalityDiscovery
from utils.graph_utils import build_edge_index, ensure_self_loops, windows_to_snapshots, GraphSnapshot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Dynamic GAT+GRU Systemic Risk model.")
    p.add_argument("--epochs", type=int, default=CONFIG.train.epochs)
    p.add_argument("--lr", type=float, default=CONFIG.train.learning_rate)
    p.add_argument("--use-nlp", action="store_true",
                    help="Run FinBERT + Groq extraction to populate the alt-data layer "
                         "(requires GROQ_API_KEY and network access). Off by default.")
    p.add_argument("--no-cache", action="store_true", help="Regenerate synthetic data instead of using the cache.")
    p.add_argument("--device", type=str, default=CONFIG.train.device)
    return p.parse_args()


def build_alt_nlp_layer(panel, cfg) -> np.ndarray:
    """
    Populates the alt-data (NLP) layer via FinBERT + Groq. This is
    intentionally OFF by default in a smoke-test run (see --use-nlp)
    because it makes real network calls per institution and requires a
    GROQ_API_KEY; when disabled, feature_pyramid.py falls back to a
    zero-filled layer so the rest of the pipeline (GAT/GRU/causal
    discovery/MC Dropout) is still fully exercised end-to-end.

    In production this function would instead read from a pre-computed,
    cached table of daily FinBERT scores and quarterly Groq filing
    extractions (see data/finbert_extractor.py and
    data/groq_10k_parser.py), rather than calling the APIs synchronously
    inside the training loop.
    """
    from data.finbert_extractor import FinBERTSentimentExtractor

    n, t = panel.traditional.shape[0], panel.traditional.shape[1]
    alt = np.zeros((n, t, cfg.feature_dims.alt_nlp), dtype=np.float32)

    extractor = FinBERTSentimentExtractor(cfg.finbert)
    # Illustrative: score a single representative headline per bank per
    # week and forward-fill, rather than per-day, to bound API/GPU cost
    # for this demo run. Replace with your real ingested headline feed.
    placeholder_headlines = {
        ticker: [f"{ticker} maintains stable financial position amid market conditions"]
        for ticker in panel.tickers
    }
    for i, ticker in enumerate(panel.tickers):
        score = extractor.daily_aggregate(placeholder_headlines[ticker])
        alt[i, :, 0] = score  # finbert_sentiment column, held flat as a placeholder baseline

    # Groq 10-K/earnings-call extraction is quarterly and requires a
    # GROQ_API_KEY; left as zeros here unless explicitly wired up to a
    # real filings feed -- see data/groq_10k_parser.py for the call.
    return alt


def compute_pos_weight(y_windows: np.ndarray, cap: float) -> torch.Tensor:
    """
    Financial crises are rare events, so naive BCE loss would let the
    model achieve deceptively low loss by simply always predicting
    "no distress". We reweight the positive class inversely to its
    frequency (capped at `cap` to avoid an unstable, exploding-gradient
    weight if a given training window happens to have almost no
    positive examples at all).
    """
    pos = y_windows.sum()
    neg = y_windows.size - pos
    if pos == 0:
        return torch.tensor(cap)
    weight = min(neg / pos, cap)
    return torch.tensor(weight, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    snapshots: list,
    optimizer,
    loss_fn,
    device: str,
    train_mode: bool,
    grad_clip: float,
):
    model.train() if train_mode else model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for snap in snapshots:
            x_seq = snap.x_seq.to(device)
            edge_index = snap.edge_index.to(device)
            y = snap.y.to(device)

            logits, _ = model(x_seq, edge_index, return_attention=False)
            loss = loss_fn(logits, y)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            all_labels.append(y.detach().cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    avg_loss = total_loss / max(len(snapshots), 1)

    metrics = {"loss": avg_loss}
    if len(np.unique(all_labels)) > 1:
        metrics["auroc"] = roc_auc_score(all_labels, all_probs)
        metrics["auprc"] = average_precision_score(all_labels, all_probs)
    else:
        metrics["auroc"], metrics["auprc"] = float("nan"), float("nan")
    return metrics


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    torch.manual_seed(CONFIG.data.seed)
    np.random.seed(CONFIG.data.seed)

    print(f"[1/6] Loading data panel (device={device}) ...")
    panel = load_panel(CONFIG.data, CONFIG.feature_dims, use_cache=not args.no_cache)
    print(f"      {len(panel.tickers)} institutions x {panel.traditional.shape[1]} trading days, "
          f"distress rate={panel.labels.mean():.3%}")

    alt_nlp = None
    if args.use_nlp:
        print("[2/6] Building alt-data (NLP) layer via FinBERT/Groq ...")
        alt_nlp = build_alt_nlp_layer(panel, CONFIG)
    else:
        print("[2/6] Skipping live NLP extraction (--use-nlp not set); alt-data layer = zeros.")

    print("[3/6] Assembling + normalizing the Feature Pyramid ...")
    builder = FeaturePyramidBuilder(CONFIG.data, CONFIG.feature_dims)
    feat = builder.build(panel, alt_nlp_features=alt_nlp)

    train_slice, val_slice, test_slice = chronological_split(
        panel, CONFIG.data.val_fraction, CONFIG.data.test_fraction
    )
    feat_norm, normalizer = FeaturePyramidBuilder.normalize(feat, train_slice)

    print("[4/6] Running Granger causality discovery on the training slice ...")
    # CDS spread is column 0 of the market layer (see data_loader._simulate_market);
    # it is the most liquid, fastest-updating risk indicator, which makes it the
    # right scalar signal to test lead-lag causality on (see causal_discovery.py docstring).
    causal_series = panel.market[:, train_slice, 0]
    discovery = GrangerCausalityDiscovery(CONFIG.causal)
    adjacency, edges = discovery.discover(
        causal_series, window=min(CONFIG.data.causal_window, causal_series.shape[1]), stride=20
    )
    adjacency = ensure_self_loops(adjacency)
    print(f"      Discovered {len(edges)} directed causal edges "
          f"(+{len(panel.tickers)} self-loops); avg in-degree={adjacency.sum() / len(panel.tickers):.1f}")
    edge_index = build_edge_index(adjacency, device=device)

    print("[5/6] Windowing sequences and building graph snapshots ...")
    x_windows, y_windows, end_indices = make_sequence_windows(feat_norm, CONFIG.data.sequence_length)
    all_snapshots = windows_to_snapshots(x_windows, y_windows, end_indices, edge_index, device=device)

    # Map each window to train/val/test by the ABSOLUTE day its label is
    # anchored on (end_indices), preserving strict chronological order.
    def in_slice(snap: GraphSnapshot, sl: slice) -> bool:
        lo = sl.start or 0
        hi = sl.stop if sl.stop is not None else float("inf")
        return lo <= snap.end_date_idx < hi

    train_snaps = [s for s in all_snapshots if in_slice(s, train_slice)]
    val_snaps = [s for s in all_snapshots if in_slice(s, val_slice)]
    test_snaps = [s for s in all_snapshots if in_slice(s, test_slice)]
    print(f"      train={len(train_snaps)} val={len(val_snaps)} test={len(test_snaps)} windows")

    print("[6/6] Training SpatioTemporalRiskGNN ...")
    model = SpatioTemporalRiskGNN(CONFIG.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=CONFIG.train.weight_decay)

    pos_weight = compute_pos_weight(
        np.array([s.y.cpu().numpy() for s in train_snaps]), CONFIG.train.max_pos_weight
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"      Using pos_weight={pos_weight.item():.2f} to counter class imbalance in the rare-event label.")

    os.makedirs(CONFIG.train.checkpoint_dir, exist_ok=True)
    best_val_auprc, best_epoch, patience_counter = -1.0, -1, 0
    ckpt_path = os.path.join(CONFIG.train.checkpoint_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_snaps, optimizer, loss_fn, device, train_mode=True,
                                   grad_clip=CONFIG.train.grad_clip_norm)
        val_metrics = run_epoch(model, val_snaps, optimizer, loss_fn, device, train_mode=False,
                                 grad_clip=CONFIG.train.grad_clip_norm)
        dt = time.time() - t0

        print(f"      epoch {epoch:03d}/{args.epochs} | "
              f"train loss={train_metrics['loss']:.4f} auprc={train_metrics['auprc']:.3f} | "
              f"val loss={val_metrics['loss']:.4f} auprc={val_metrics['auprc']:.3f} auroc={val_metrics['auroc']:.3f} "
              f"| {dt:.1f}s")

        # val AUPRC can legitimately be NaN if a given validation window
        # happens to contain zero positive-class examples (plausible with
        # a small synthetic panel and a rare-event label). Fall back to
        # (negative) val loss as the selection criterion in that case so
        # a checkpoint is always produced, rather than silently never
        # saving and crashing at test-evaluation time.
        current_score = val_metrics["auprc"] if not np.isnan(val_metrics["auprc"]) else -val_metrics["loss"]
        is_first_epoch = best_epoch == -1
        if is_first_epoch or current_score > best_val_auprc:
            best_val_auprc, best_epoch, patience_counter = current_score, epoch, 0
            torch.save({"model_state_dict": model.state_dict(),
                        "config": CONFIG.to_dict(),
                        "normalizer_mean": normalizer.mean_,
                        "normalizer_std": normalizer.std_,
                        "adjacency": adjacency,
                        "tickers": panel.tickers}, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= CONFIG.train.early_stopping_patience:
                print(f"      Early stopping at epoch {epoch} (best epoch={best_epoch}, "
                      f"best val score={best_val_auprc:.3f})")
                break

    print(f"\nLoading best checkpoint (epoch {best_epoch}, val score={best_val_auprc:.3f}) for test evaluation ...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_epoch(model, test_snaps, optimizer, loss_fn, device, train_mode=False,
                              grad_clip=CONFIG.train.grad_clip_norm)
    print(f"Test metrics -> loss={test_metrics['loss']:.4f} auprc={test_metrics['auprc']:.3f} "
          f"auroc={test_metrics['auroc']:.3f}")

    if test_snaps:
        print("\nRunning Monte Carlo Dropout on the most recent test snapshot for a sample probabilistic report ...")
        predictor = MCDropoutPredictor(model)
        latest = test_snaps[-1]
        result = predictor.predict(latest.x_seq.to(device), latest.edge_index.to(device))
        report = result.to_report(panel.tickers)
        report_sorted = sorted(report, key=lambda r: -r["mean_probability"])
        print(f"{'Ticker':<8} {'P(distress)':>12} {'90% CI':>20}")
        for row in report_sorted[:10]:
            ci = f"[{row['ci_lower']:.1%}, {row['ci_upper']:.1%}]"
            print(f"{row['ticker']:<8} {row['mean_probability']:>11.1%} {ci:>20}")

    print(f"\nBest model checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
