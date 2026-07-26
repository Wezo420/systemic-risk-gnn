"""
train.py
========
End-to-end training entry point, in two modes:

    * Single chronological split (default): one train/val/test cut,
      fast, good for iterating on architecture/hyperparameters.
    * Walk-forward cross-validation (--walk-forward): trains and
      evaluates across CONFIG.data.n_cv_folds expanding-window folds
      and aggregates every fold's out-of-sample predictions into one
      AUROC/AUPRC. Slower (causal discovery + training repeats per
      fold), but this is the number that should actually be reported
      anywhere, since a single split's score on a rare, clustered
      event label can be an artifact of which period you happened to
      land on rather than genuine model skill.

Pipeline (both modes):
    1. Load (or synthesize) the raw multi-layer data panel.
    2. Optionally enrich it with the Alternative/NLP layer via
       FinBERT + Groq (skipped by default -- see `--use-nlp`).
    3. For each fold (or the single split): assemble + normalize the
       Feature Pyramid using ONLY that fold's training range, run
       Granger causality discovery on that same range to build the
       causal skeleton, window into GRU-ready sequences, and train
       with a class-imbalance-aware BCE loss, gradient accumulation
       across `windows_per_step` windows per optimizer step, and a
       ReduceLROnPlateau scheduler.
    4. Evaluate out-of-sample with Monte Carlo Dropout for calibrated
       probabilities + confidence intervals, not just point estimates.

Usage
-----
    python train.py                          # quick single-split run
    python train.py --epochs 50 --use-nlp
    python train.py --walk-forward --epochs 50   # the number to report
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from config import CONFIG
from data.data_loader import load_panel, chronological_split, RawPanel
from data.feature_pyramid import FeaturePyramidBuilder, make_sequence_windows
from models.gat_gru import SpatioTemporalRiskGNN, MCDropoutPredictor
from utils.causal_discovery import GrangerCausalityDiscovery
from utils.graph_utils import (
    build_edge_index, build_dynamic_edge_indices, ensure_self_loops,
    windows_to_snapshots, windows_to_dynamic_snapshots, GraphSnapshot,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Dynamic GAT+GRU Systemic Risk model.")
    p.add_argument("--epochs", type=int, default=CONFIG.train.epochs)
    p.add_argument("--lr", type=float, default=CONFIG.train.learning_rate)
    p.add_argument("--use-nlp", action="store_true",
                    help="Populate the alt-data layer from REAL sources: FinBERT sentiment over real "
                         "news headlines (free, no key -- see data/news_headline_loader.py) and, if "
                         "--use-10k is also passed, Groq extraction over real SEC 10-Ks. Requires "
                         "network access; FinBERT alone needs no API key, --use-10k needs GROQ_API_KEY.")
    p.add_argument("--use-10k", action="store_true",
                    help="With --use-nlp: also fetch each ticker's most recent real 10-K from SEC EDGAR "
                         "(free, no key -- data/edgar_loader.py) and run Groq extraction over its Item "
                         "1A/Item 7 sections for the liquidity/capital-concern columns. Needs GROQ_API_KEY.")
    p.add_argument("--news-fetch-stride-days", type=int, default=7,
                    help="How often (trading days) to fetch a fresh batch of headlines per ticker before "
                         "forward-filling the resulting sentiment score -- see "
                         "data/news_headline_loader.py's module docstring for why this is a stride, not "
                         "a daily fetch (API call volume across a multi-year panel).")
    p.add_argument("--dynamic-universe", action="store_true",
                    help="Resolve the bank universe from live FDIC BankFind data (top institutions by "
                         "assets) instead of config.py's hardcoded DataConfig.tickers list -- see "
                         "data/universe_loader.py. NOTE: the synthetic data provider still only "
                         "recognizes tickers already in DataConfig.tickers's shape; this flag mainly "
                         "matters for a real-data run (see svb_case_study.py), included here for "
                         "discoverability and for --use-nlp's company-name resolution.")
    p.add_argument("--no-cache", action="store_true", help="Regenerate synthetic data instead of using the cache.")
    p.add_argument("--device", type=str, default=CONFIG.train.device)
    p.add_argument("--walk-forward", action="store_true",
                    help="Run K-fold expanding-window walk-forward cross-validation instead of a "
                         "single chronological split, and report an aggregated out-of-sample "
                         "AUROC/AUPRC. This is the mode whose number is defensible to report "
                         "externally (e.g. on a resume) rather than a single split's score.")
    p.add_argument("--dynamic-graph", action="store_true",
                    help="Recompute the causal skeleton periodically (every "
                         "CONFIG.causal.dynamic_recompute_stride_days) from trailing history, so "
                         "different windows can see genuinely different graphs, instead of one "
                         "static causal skeleton shared by every window in a fold.")
    return p.parse_args()


def build_alt_nlp_layer(panel, cfg, args) -> np.ndarray:
    """
    Populates the alt-data (NLP) layer with REAL sources: FinBERT
    sentiment over real headlines (data/news_headline_loader.py) and,
    optionally, Groq extraction over real 10-Ks (data/edgar_loader.py).

    Before this change, this function fed FinBERT a single hardcoded
    placeholder sentence per ticker ("{ticker} maintains stable
    financial position amid market conditions") regardless of whether
    --use-nlp was set, which produced a constant, non-predictive
    column rather than a real signal -- see data/alt_nlp_pipeline.py's
    module docstring for the full explanation. This now delegates to
    that single, correct implementation instead.
    """
    from data.alt_nlp_pipeline import build_alt_nlp_layer as _build_real_alt_nlp
    return _build_real_alt_nlp(
        panel, cfg, use_news=True, use_10k=args.use_10k, news_fetch_every_n_days=args.news_fetch_stride_days,
    )


def compute_pos_weight(y_windows: np.ndarray, cap: float) -> torch.Tensor:
    """
    Financial crises are rare events, so naive BCE loss would let the
    model achieve deceptively low loss by simply always predicting
    "no distress". We reweight the positive class inversely to its
    frequency (capped at `cap` to avoid an unstable weight if a given
    training range happens to have very few positive examples).
    """
    pos = y_windows.sum()
    neg = y_windows.size - pos
    if pos == 0:
        return torch.tensor(cap)
    weight = min(neg / pos, cap)
    return torch.tensor(weight, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    snapshots: List[GraphSnapshot],
    optimizer: Optional[torch.optim.Optimizer],
    loss_fn: nn.Module,
    device: str,
    train_mode: bool,
    grad_clip: float,
    windows_per_step: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """
    Runs one pass over `snapshots`. When train_mode=True, gradients from
    up to `windows_per_step` windows are accumulated (averaged) before
    a single optimizer.step(), which lowers gradient variance relative
    to pure window-by-window SGD (windows_per_step=1). Shuffling WHICH
    windows land in a given accumulation group is safe here: every
    window in `snapshots` is already restricted to one fold's range, so
    changing the ORDER gradients are applied in does not leak
    information across time, unlike shuffling the days WITHIN a window.

    Returns (metrics_dict, concatenated_probs, concatenated_labels) so
    callers can both log per-epoch metrics and aggregate raw
    predictions across folds for a walk-forward summary.
    """
    if not snapshots:
        empty = np.array([])
        return {"loss": float("nan"), "auroc": float("nan"), "auprc": float("nan")}, empty, empty

    model.train() if train_mode else model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []

    order = list(range(len(snapshots)))
    if train_mode and rng is not None:
        rng.shuffle(order)

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        accum_count = 0
        if train_mode:
            optimizer.zero_grad()

        for pos, idx in enumerate(order):
            snap = snapshots[idx]
            x_seq = snap.x_seq.to(device)
            edge_index = snap.edge_index.to(device)
            y = snap.y.to(device)

            logits, _ = model(x_seq, edge_index, return_attention=False)
            loss = loss_fn(logits, y)

            if train_mode:
                (loss / windows_per_step).backward()
                accum_count += 1
                is_last = pos == len(order) - 1
                if accum_count >= windows_per_step or is_last:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
                    accum_count = 0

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
    return metrics, all_probs, all_labels


def prepare_snapshots(
    panel: RawPanel, alt_nlp: Optional[np.ndarray], train_slice: slice, device: str, dynamic: bool = False
):
    """
    Builds normalized features (fit ONLY on `train_slice`, to avoid
    lookahead leakage) and windowed GraphSnapshots spanning the FULL
    series. The caller then selects whichever windows it needs (train/
    val/test, or a walk-forward fold's ranges) by absolute day index.

    Two causal-graph modes:
      * dynamic=False (default): ONE causal skeleton, discovered from
        `train_slice` only, shared by every window.
      * dynamic=True: a SEQUENCE of causal skeletons covering the
        FULL series (train+val+test alike), each computed from only
        the trailing `causal_window` days before it -- see
        GrangerCausalityDiscovery.discover_dynamic. This is safe to
        apply across the whole series without lookahead, since each
        period's graph only ever looks backward from that period.

    Returns (all_snapshots, adjacency_for_logging, edges_for_logging, normalizer).
    In dynamic mode, adjacency_for_logging/edges_for_logging are the
    MOST RECENT period's graph (for a representative log line); the
    full per-period detail lives in the snapshots themselves.
    """
    builder = FeaturePyramidBuilder(CONFIG.data, CONFIG.feature_dims)
    feat = builder.build(panel, alt_nlp_features=alt_nlp)
    feat_norm, normalizer = FeaturePyramidBuilder.normalize(feat, train_slice)

    # CDS spread is column 0 of the market layer (see data_loader._simulate_market).
    discovery = GrangerCausalityDiscovery(CONFIG.causal)
    x_windows, y_windows, end_indices = make_sequence_windows(feat_norm, CONFIG.data.sequence_length)

    if dynamic:
        causal_series = panel.market[:, :, 0]  # full series -- each period looks only backward from itself
        periods = discovery.discover_dynamic(
            causal_series,
            window=CONFIG.data.causal_window,
            recompute_stride_days=CONFIG.causal.dynamic_recompute_stride_days,
        )
        dynamic_edges = build_dynamic_edge_indices(periods, device=device)
        all_snapshots = windows_to_dynamic_snapshots(x_windows, y_windows, end_indices, dynamic_edges, device=device)
        adjacency, edges = (periods[-1].adjacency, periods[-1].edges) if periods else (None, [])
        print(f"      Dynamic mode: {len(periods)} causal graphs computed "
              f"(recomputed every {CONFIG.causal.dynamic_recompute_stride_days} days)")
    else:
        causal_series = panel.market[:, train_slice, 0]
        adjacency, edges = discovery.discover(
            causal_series, window=min(CONFIG.data.causal_window, causal_series.shape[1]), stride=20
        )
        adjacency = ensure_self_loops(adjacency)
        edge_index = build_edge_index(adjacency, device=device)
        all_snapshots = windows_to_snapshots(x_windows, y_windows, end_indices, edge_index, device=device)

    return all_snapshots, adjacency, edges, normalizer


def snapshots_in_range(snapshots: List[GraphSnapshot], lo: int, hi: int) -> List[GraphSnapshot]:
    return [s for s in snapshots if lo <= s.end_date_idx < hi]


def train_model(
    model: nn.Module,
    train_snaps: List[GraphSnapshot],
    val_snaps: List[GraphSnapshot],
    epochs: int,
    lr: float,
    device: str,
    windows_per_step: int,
    fold_label: str = "",
) -> Tuple[Optional[dict], int, float]:
    """
    Runs the epoch loop for one fold (or the single split), with
    gradient-accumulated mini-batching, ReduceLROnPlateau, and early
    stopping on validation AUPRC (falling back to negative validation
    loss if a given fold's validation slice happens to have zero
    positive examples, which is now rare after the panel-length/label
    fixes but not impossible for a small fold). Returns the best
    epoch's state_dict (in CPU memory, not written to disk here), the
    epoch it came from, and its selection score.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=CONFIG.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min",
        factor=CONFIG.train.lr_scheduler_factor,
        patience=CONFIG.train.lr_scheduler_patience,
    )

    pos_weight = compute_pos_weight(
        np.array([s.y.cpu().numpy() for s in train_snaps]), CONFIG.train.max_pos_weight
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    prefix = f"[{fold_label}] " if fold_label else ""
    print(f"      {prefix}pos_weight={pos_weight.item():.2f} | train={len(train_snaps)} val={len(val_snaps)} windows")

    rng = np.random.default_rng(CONFIG.data.seed)
    best_score, best_epoch, best_state, patience_counter = -1e18, -1, None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics, _, _ = run_epoch(
            model, train_snaps, optimizer, loss_fn, device, train_mode=True,
            grad_clip=CONFIG.train.grad_clip_norm, windows_per_step=windows_per_step, rng=rng,
        )
        val_metrics, _, _ = run_epoch(
            model, val_snaps, optimizer, loss_fn, device, train_mode=False,
            grad_clip=CONFIG.train.grad_clip_norm,
        )
        dt = time.time() - t0

        print(f"      {prefix}epoch {epoch:03d}/{epochs} | "
              f"train loss={train_metrics['loss']:.4f} auprc={train_metrics['auprc']:.3f} | "
              f"val loss={val_metrics['loss']:.4f} auprc={val_metrics['auprc']:.3f} auroc={val_metrics['auroc']:.3f} "
              f"| lr={optimizer.param_groups[0]['lr']:.1e} | {dt:.1f}s")

        if not np.isnan(val_metrics["loss"]):
            scheduler.step(val_metrics["loss"])

        current_score = val_metrics["auprc"] if not np.isnan(val_metrics["auprc"]) else -val_metrics["loss"]
        is_first_epoch = best_epoch == -1
        if is_first_epoch or current_score > best_score:
            best_score, best_epoch, patience_counter = current_score, epoch, 0
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= CONFIG.train.early_stopping_patience:
                print(f"      {prefix}early stopping at epoch {epoch} "
                      f"(best epoch={best_epoch}, best val score={best_score:.3f})")
                break

    return best_state, best_epoch, best_score


def run_single_split(panel: RawPanel, alt_nlp: Optional[np.ndarray], device: str, args) -> None:
    train_slice, val_slice, test_slice = chronological_split(
        panel, CONFIG.data.val_fraction, CONFIG.data.test_fraction
    )
    print("[3/6] Assembling features + running Granger causality discovery ...")
    all_snapshots, adjacency, edges, normalizer = prepare_snapshots(
        panel, alt_nlp, train_slice, device, dynamic=args.dynamic_graph
    )
    if not args.dynamic_graph:
        print(f"      Discovered {len(edges)} directed causal edges "
              f"(+{len(panel.tickers)} self-loops); avg in-degree={adjacency.sum() / len(panel.tickers):.1f}")

    print("[4/6] Windowing sequences and building graph snapshots ...")
    train_snaps = snapshots_in_range(all_snapshots, train_slice.start or 0, train_slice.stop)
    val_snaps = snapshots_in_range(all_snapshots, val_slice.start, val_slice.stop)
    test_snaps = snapshots_in_range(all_snapshots, test_slice.start, test_slice.stop)
    print(f"      train={len(train_snaps)} val={len(val_snaps)} test={len(test_snaps)} windows")

    print("[5/6] Training SpatioTemporalRiskGNN ...")
    model = SpatioTemporalRiskGNN(CONFIG.model).to(device)
    best_state, best_epoch, best_score = train_model(
        model, train_snaps, val_snaps, args.epochs, args.lr, device, CONFIG.train.windows_per_step,
    )

    os.makedirs(CONFIG.train.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(CONFIG.train.checkpoint_dir, "best_model.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save({"model_state_dict": best_state, "config": CONFIG.to_dict(),
                    "normalizer_mean": normalizer.mean_, "normalizer_std": normalizer.std_,
                    "adjacency": adjacency, "tickers": panel.tickers}, ckpt_path)

    print(f"\n[6/6] Loading best checkpoint (epoch {best_epoch}, val score={best_score:.3f}) for test evaluation ...")
    test_metrics, _, _ = run_epoch(
        model, test_snaps, None, nn.BCEWithLogitsLoss(), device, train_mode=False, grad_clip=0.0,
    )
    print(f"Test metrics -> loss={test_metrics['loss']:.4f} auprc={test_metrics['auprc']:.3f} "
          f"auroc={test_metrics['auroc']:.3f}")
    if np.isnan(test_metrics["auroc"]):
        print("NOTE: test AUROC is nan, meaning this particular split's test slice has only one class present.")
        print("      Re-run with --walk-forward for a robust, defensible aggregate number instead.")

    _print_mc_dropout_report(model, test_snaps, panel.tickers, device)
    print(f"\nBest model checkpoint saved to: {ckpt_path}")


def run_walk_forward(panel: RawPanel, alt_nlp: Optional[np.ndarray], device: str, args) -> None:
    n_folds = CONFIG.data.n_cv_folds
    total_days = panel.labels.shape[1]
    min_train_days = max(
        CONFIG.data.causal_window + CONFIG.data.sequence_length + 100,
        total_days // (n_folds + 1),
    )
    fold_size = (total_days - min_train_days) // n_folds
    if fold_size <= CONFIG.data.sequence_length:
        raise ValueError(
            "Panel too short for the requested number of walk-forward folds; "
            "increase CONFIG.data.min_total_days or lower CONFIG.data.n_cv_folds."
        )

    all_test_probs: List[np.ndarray] = []
    all_test_labels: List[np.ndarray] = []
    fold_metrics = []
    last_ckpt = None

    for k in range(n_folds):
        train_end = min_train_days + k * fold_size
        test_start = train_end
        test_end = total_days if k == n_folds - 1 else train_end + fold_size
        val_start = int(train_end * 0.85)  # last ~15% of each fold's training range is held out for early stopping

        train_slice = slice(0, val_start)
        val_slice = slice(val_start, train_end)
        test_slice = slice(test_start, test_end)

        print(f"\n=== Walk-forward fold {k + 1}/{n_folds}: "
              f"train=[0,{val_start}) val=[{val_start},{train_end}) test=[{test_start},{test_end}) ===")

        all_snapshots, adjacency, edges, normalizer = prepare_snapshots(
            panel, alt_nlp, train_slice, device, dynamic=args.dynamic_graph
        )
        train_snaps = snapshots_in_range(all_snapshots, 0, val_start)
        val_snaps = snapshots_in_range(all_snapshots, val_start, train_end)
        test_snaps = snapshots_in_range(all_snapshots, test_start, test_end)
        if not args.dynamic_graph:
            print(f"      {len(edges)} causal edges discovered")

        if not train_snaps or not test_snaps:
            print("      Skipping fold: not enough windows in range.")
            continue

        model = SpatioTemporalRiskGNN(CONFIG.model).to(device)
        best_state, best_epoch, best_score = train_model(
            model, train_snaps, val_snaps, args.epochs, args.lr, device, CONFIG.train.windows_per_step,
            fold_label=f"fold {k + 1}/{n_folds}",
        )
        if best_state is not None:
            model.load_state_dict(best_state)

        test_metrics, test_probs, test_labels = run_epoch(
            model, test_snaps, None, nn.BCEWithLogitsLoss(), device, train_mode=False, grad_clip=0.0,
        )
        print(f"      Fold {k + 1} OOS test: loss={test_metrics['loss']:.4f} "
              f"auroc={test_metrics['auroc']:.3f} auprc={test_metrics['auprc']:.3f} (best epoch={best_epoch})")

        all_test_probs.append(test_probs)
        all_test_labels.append(test_labels)
        fold_metrics.append(test_metrics)

        os.makedirs(CONFIG.train.checkpoint_dir, exist_ok=True)
        last_ckpt = os.path.join(CONFIG.train.checkpoint_dir, f"fold_{k + 1}_model.pt")
        if best_state is not None:
            torch.save({"model_state_dict": best_state, "config": CONFIG.to_dict(),
                        "normalizer_mean": normalizer.mean_, "normalizer_std": normalizer.std_,
                        "adjacency": adjacency, "tickers": panel.tickers}, last_ckpt)

    if not all_test_labels:
        print("\nNo folds produced usable test windows; nothing to aggregate.")
        return

    overall_probs = np.concatenate(all_test_probs)
    overall_labels = np.concatenate(all_test_labels)
    has_both_classes = len(np.unique(overall_labels)) > 1
    overall_auroc = roc_auc_score(overall_labels, overall_probs) if has_both_classes else float("nan")
    overall_auprc = average_precision_score(overall_labels, overall_probs) if has_both_classes else float("nan")

    print("\n=== Walk-forward summary ===")
    for k, m in enumerate(fold_metrics):
        print(f"  fold {k + 1}: auroc={m['auroc']:.3f} auprc={m['auprc']:.3f}")
    print(f"  AGGREGATE out-of-sample AUROC={overall_auroc:.3f}  AUPRC={overall_auprc:.3f}")
    print(f"  ({len(overall_labels)} pooled (window, institution) predictions across "
          f"{len(fold_metrics)} out-of-sample folds, {int(overall_labels.sum())} positive)")
    print("  Report THIS aggregate number, not any single fold's score.")
    if last_ckpt:
        print(f"\nLast fold's checkpoint saved to: {last_ckpt}")


def _print_mc_dropout_report(model, test_snaps, tickers, device) -> None:
    if not test_snaps:
        return
    print("\nRunning Monte Carlo Dropout on the most recent test snapshot for a sample probabilistic report ...")
    predictor = MCDropoutPredictor(model)
    latest = test_snaps[-1]
    result = predictor.predict(latest.x_seq.to(device), latest.edge_index.to(device))
    report = result.to_report(tickers)
    report_sorted = sorted(report, key=lambda r: -r["mean_probability"])
    print(f"{'Ticker':<8} {'P(distress)':>12} {'90% CI':>20}")
    for row in report_sorted[:10]:
        ci = f"[{row['ci_lower']:.1%}, {row['ci_upper']:.1%}]"
        print(f"{row['ticker']:<8} {row['mean_probability']:>11.1%} {ci:>20}")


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
        print("[2/6] Building alt-data (NLP) layer from REAL sources (headlines"
              + (" + 10-Ks" if args.use_10k else "") + ") ...")
        alt_nlp = build_alt_nlp_layer(panel, CONFIG, args)
    else:
        print("[2/6] Skipping live NLP extraction (--use-nlp not set); alt-data layer = zeros.")

    if args.walk_forward:
        run_walk_forward(panel, alt_nlp, device, args)
    else:
        run_single_split(panel, alt_nlp, device, args)


if __name__ == "__main__":
    main()
