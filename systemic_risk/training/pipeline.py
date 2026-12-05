r"""
systemic_risk/training/pipeline.py
==================================
Leakage-safe preparation and fitting of one train/validation split.

Timeline of a split (indices into the panel's date axis)::

    [0 ............ fit_end) [embargo] [val_start ...... val_end) [embargo] [test ...]
     \__ Granger screen,                \__ early stopping, nested hyper-
         normalisation, GNN + baseline      parameter selection and alarm-
         training (labels end here)         threshold calibration

Labels at day t look `horizon` days ahead, so a gap (embargo) of at least
the horizon separates each block from the next: no training label can
peek into the validation period, and no validation label into the test
period.

The dynamic Granger graphs are estimated once for the whole panel,
because each graph period only uses returns from BEFORE its own start
date, so it is causal by construction and safe to share across folds.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from systemic_risk.config import Config
from systemic_risk.data.panel import BARS_PER_DAY, Panel
from systemic_risk.features.granger import GraphPeriod, dynamic_granger_graphs, screen_features
from systemic_risk.features.pyramid import FeatureMatrix, build_feature_matrix
from systemic_risk.graph.snapshots import SnapshotGraphs, window_ends
from systemic_risk.models.camels import CamelsCompositeTrigger, CamelsLogit, FeatureLogit
from systemic_risk.training.trainer import TrainResult, predict, train_gnn


def load_or_build_graphs(panel: Panel, cfg: Config, verbose: bool = True) -> List[GraphPeriod]:
    """Dynamic Granger graphs for the whole panel, cached on disk (keyed by panel + Granger settings)."""
    g = cfg.granger
    key = json.dumps({"dates": [str(panel.dates[0]), str(panel.dates[-1]), panel.n_steps], "tickers": panel.tickers,
                      "lag": g.edge_lag, "alpha": g.edge_alpha, "fdr": g.edge_fdr, "win": g.edge_window_days,
                      "stride": g.edge_recompute_days, "maxp": g.max_parents}, sort_keys=True)
    if g.edge_sampling_days != 1:     # keeps the cache key of the original daily spec unchanged
        key += f"|sampling={g.edge_sampling_days}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = Path(cfg.data.cache_dir) / f"graphs_{digest}.npz"
    if path.exists():
        z = np.load(path)
        return [GraphPeriod(int(s), int(e), a.astype(bool), p) for s, e, a, p in
                zip(z["starts"], z["ends"], z["adj"], z["pvals"])]
    if verbose:
        print("  estimating dynamic Granger-causality graphs (one-off, cached) ...")
    periods = dynamic_granger_graphs(panel.returns, g, BARS_PER_DAY[panel.frequency])
    np.savez_compressed(path, starts=[p.start for p in periods], ends=[p.end for p in periods],
                        adj=np.stack([p.adjacency for p in periods]), pvals=np.stack([p.pvalues for p in periods]))
    return periods


@dataclass
class SplitResult:
    selected: Dict[str, List[str]]
    granger_report: list
    fm: FeatureMatrix
    gnn: TrainResult
    train_ends: List[int]
    val_ends: List[int]
    val_scores: Dict[str, np.ndarray] = field(default_factory=dict)     # model -> [len(val_ends), N]
    baselines: Dict[str, object] = field(default_factory=dict)
    params: dict = field(default_factory=dict)                          # winning tuning-grid overrides
    tuning: List[dict] = field(default_factory=list)                    # every candidate's validation score


def apply_overrides(cfg: Config, overrides: dict) -> Config:
    """Independent copy of `cfg` with "<section>.<field>" overrides applied."""
    c = copy.deepcopy(cfg)
    for key, value in overrides.items():
        section, name = key.split(".")
        if not hasattr(getattr(c, section), name):
            raise KeyError(f"Unknown config field {key!r}")
        setattr(getattr(c, section), name, value)
    return c


def fit_split(panel: Panel, graphs: SnapshotGraphs, cfg: Config, fit_end: int, val_start: int, val_end: int,
              verbose: bool = True, log_prefix: str = "", mc_passes: Optional[int] = None,
              fit_start: int = 0) -> SplitResult:
    """Granger screen + features + nested selection over cfg.eval.tuning_grid + baselines, for one split.

    The fit window is [fit_start, fit_end). fit_start > 0 is only used by
    the 2008 crisis hold-out, whose training data lies after the test span.
    """
    seq = cfg.train.sequence_length
    fit_slice = slice(fit_start, fit_end)

    # 1. Granger feature screen on the fit window only.
    selected, report = screen_features(panel.pillars, panel.feature_names, panel.distress_proxy, fit_slice, cfg.granger)
    if verbose:
        kept = {k: len(v) for k, v in selected.items()}
        print(f"    {log_prefix}Granger-selected features per pillar: {kept}")

    # 2. Feature matrix normalised with fit-window statistics.
    fm = build_feature_matrix(panel, selected, fit_slice)
    cfg.model.in_channels = fm.x.shape[-1]

    # 3. GNN: train every candidate on the fit window, keep the one with the
    #    best validation AUPRC (test data is never looked at here).
    train_ends = window_ends(fit_start, fit_end, seq)
    val_ends = window_ends(val_start, val_end, seq)
    grid = cfg.eval.tuning_grid or ({},)
    best, best_params, tuning = None, {}, []
    for k, overrides in enumerate(grid):
        c = apply_overrides(cfg, overrides)
        tag = f"{log_prefix}cand {k + 1}/{len(grid)} " if len(grid) > 1 else log_prefix
        if verbose and len(grid) > 1:
            print(f"    {tag}{overrides or 'defaults'}")
        gnn = train_gnn(fm.x, panel.labels, panel.label_mask, graphs, train_ends, val_ends, c.model, c.train,
                        verbose=verbose, log_prefix=tag)
        tuning.append({"params": overrides, "best_epoch": gnn.best_epoch, "val_auprc": gnn.best_val_auprc})
        if best is None or gnn.best_val_auprc > best.best_val_auprc:
            best, best_params = gnn, overrides
    if verbose and len(grid) > 1:
        print(f"    {log_prefix}selected on validation: {best_params or 'defaults'} (val AUPRC {best.best_val_auprc:.3f})")

    res = SplitResult(selected, report, fm, best, train_ends, val_ends, params=best_params, tuning=tuning)
    passes = cfg.model.mc_passes if mc_passes is None else mc_passes
    res.val_scores["gnn"], _ = predict(best.model, fm.x, panel.labels, panel.label_mask, graphs, val_ends, seq,
                                       cfg.train.device, mc_passes=passes)

    # 4. Baselines on the identical fit window.
    baselines = {
        "camels_composite": CamelsCompositeTrigger().fit(panel, fit_slice),
        "camels_logit": CamelsLogit().fit(panel, fit_slice),
        "feature_logit": FeatureLogit(fm.x.astype(np.float64)).fit(panel, fit_slice),
    }
    res.baselines = baselines
    vidx = np.asarray(val_ends, dtype=int)
    for name, model in baselines.items():
        res.val_scores[name] = model.score(panel)[:, vidx].T
    return res


def baseline_scores_at(res: SplitResult, panel: Panel, ends) -> Dict[str, np.ndarray]:
    idx = np.asarray(ends, dtype=int)
    return {name: m.score(panel)[:, idx].T for name, m in res.baselines.items()}
