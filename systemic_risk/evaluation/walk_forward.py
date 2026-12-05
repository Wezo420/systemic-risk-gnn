"""
systemic_risk/evaluation/walk_forward.py
========================================
Expanding-window walk-forward benchmark (the crisis-detection benchmark).

For each fold k with test period [test_start_k, test_start_{k+1}):
  1. fit window   = [panel start, val_start - embargo)
     validation   = pre-test span holding the most recent share of pre-test
                    distress events (split_indices)
     test         = [test_start_k, next test start), after an embargo
  2. Granger feature screen + normalisation + GNN/baseline training on the
     fit window (training/pipeline.py); early stopping AND hyper-parameter
     selection (EvalConfig.tuning_grid) on that fold's validation slice.
  3. Alarm thresholds for every model at the same validation false-positive
     rate (EvalConfig.alarm_fpr).
  4. Out-of-sample MC-Dropout predictions on the test period.

Outputs pooled over all folds:
  * AUC-ROC / AUPRC of the GNN and each baseline with block-bootstrap CIs,
    plus paired AUC differences (GNN - baseline);
  * lead time per distress event at matched false-alarm rates, and the
    paired early-warning advantage of the GNN over the CAMELS trigger.

Each test period is scored exactly once, by the single candidate chosen on
validation; the per-candidate validation scores are saved in the report so
the selection can be audited.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from systemic_risk.config import Config
from systemic_risk.data.panel import BARS_PER_DAY, Panel
from systemic_risk.evaluation.metrics import (block_bootstrap_ci, event_lead_times, safe_auc, safe_auprc,
                                              summarize_leads, threshold_at_fpr)
from systemic_risk.graph.snapshots import SnapshotGraphs, window_ends
from systemic_risk.training.pipeline import baseline_scores_at, fit_split, load_or_build_graphs
from systemic_risk.training.trainer import predict

MODELS = ("gnn", "camels_composite", "camels_logit", "feature_logit")


def split_indices(panel: Panel, cfg: Config, test_start: int):
    """(fit_end, val_start, val_end) for a test period starting at index `test_start`.

    val_end   = test_start - embargo                     (validation labels end before the test)
    val_start = a horizon-plus-window before the k-th most recent bank-level distress
                event with event.t < val_end (k = EvalConfig.val_events), so the
                event's whole label build-up lies inside validation
    fit_end   = val_start - embargo
    """
    e = cfg.eval
    bpd = BARS_PER_DAY[panel.frequency]
    emb = e.embargo_days * bpd
    val_end = test_start - emb
    ev_t = sorted(int(ev.t) for ev in panel.events if ev.t < val_end)
    k = e.val_events
    if len(ev_t) < k:
        val_start = int(0.8 * val_end)              # too little history: fall back to the last 20% of time
    else:
        lead_in = (cfg.labels.horizon_days + cfg.train.sequence_length) * bpd
        val_start = max(ev_t[-k] - lead_in, emb + cfg.train.sequence_length * bpd)
    return val_start - emb, val_start, val_end


def fold_boundaries(panel: Panel, cfg: Config) -> List[dict]:
    """Index boundaries of every walk-forward fold."""
    e = cfg.eval
    starts = [panel.date_index(s) for s in e.test_starts] + [panel.date_index(e.test_end) + 1]
    folds = []
    for k in range(len(e.test_starts)):
        test_lo, test_hi = starts[k], min(starts[k + 1], panel.n_steps)
        fit_end, val_start, val_end = split_indices(panel, cfg, test_lo)
        folds.append({"fold": k + 1, "fit_start": 0, "fit_end": fit_end, "val_start": val_start, "val_end": val_end,
                      "test_start": test_lo, "test_end": test_hi,
                      "test_period": f"{panel.dates[test_lo].date()}..{panel.dates[test_hi - 1].date()}",
                      "val_period": f"{panel.dates[val_start].date()}..{panel.dates[val_end - 1].date()}"})
    return folds


def holdout_boundaries(panel: Panel, cfg: Config) -> List[dict]:
    """The single fold of the 2008 crisis hold-out (EvalConfig.crisis_holdout), training on LATER data.

    [test ...] [gap] [fit_start ... fit_end) [emb] [val_start ... panel end)
    * fit_start leaves a gap of horizon + sequence_length after the test span,
      so no training window's inputs or labels overlap the test period
      (purging, Lopez de Prado, 2018, ch. 7) and no test label overlaps
      training;
    * validation is chosen by exactly the same event-anchored rule as the
      walk-forward folds (split_indices), applied at the END of the panel:
      it holds the `val_events` most recent distress events.
    """
    bpd = BARS_PER_DAY[panel.frequency]
    lo, hi = cfg.eval.crisis_holdout
    test_lo, test_hi = panel.date_index(lo), panel.date_index(hi) + 1
    fit_start = test_hi + (cfg.labels.horizon_days + cfg.train.sequence_length) * bpd
    fit_end, val_start, val_end = split_indices(panel, cfg, panel.n_steps + cfg.eval.embargo_days * bpd)
    if not fit_start < fit_end:
        raise ValueError("crisis hold-out leaves no training data after the test span")
    return [{"fold": 1, "fit_start": fit_start, "fit_end": fit_end, "val_start": val_start, "val_end": val_end,
             "test_start": test_lo, "test_end": test_hi,
             "fit_period": f"{panel.dates[fit_start].date()}..{panel.dates[fit_end - 1].date()}",
             "test_period": f"{panel.dates[test_lo].date()}..{panel.dates[test_hi - 1].date()}",
             "val_period": f"{panel.dates[val_start].date()}..{panel.dates[val_end - 1].date()}"}]


def _fill_nan(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Replace NaN scores (e.g. no call report yet) with the median validation score (a neutral value)."""
    med = np.nanmedian(ref) if np.isfinite(ref).any() else 0.0
    return np.where(np.isfinite(s), s, med)


def run_walk_forward(panel: Panel, cfg: Config, out_dir: Optional[str] = None, folds: Optional[List[int]] = None,
                     evaluate_test: bool = True, verbose: bool = True, fold_specs: Optional[List[dict]] = None,
                     label: str = "walk_forward") -> dict:
    """Evaluate every fold and pool the out-of-sample predictions.

    `fold_specs` replaces the walk-forward schedule (used by the 2008 crisis
    hold-out, see holdout_boundaries); `label` prefixes the output files.
    """
    t0 = time.time()
    periods = load_or_build_graphs(panel, cfg, verbose)
    graphs = SnapshotGraphs(periods, panel.active)
    seq = cfg.train.sequence_length
    n, t_len = panel.n_nodes, panel.n_steps

    test_scores = {m: np.full((n, t_len), np.nan) for m in MODELS}
    test_std = np.full((n, t_len), np.nan)
    alarms = {m: np.zeros((n, t_len), dtype=bool) for m in MODELS}
    eval_days = np.zeros(t_len, dtype=bool)
    fold_reports = []
    split_cache = {}

    for fb in (fold_specs if fold_specs is not None else fold_boundaries(panel, cfg)):
        if folds and fb["fold"] not in folds:
            continue
        tag = f"fold {fb['fold']} "
        n_train_events = sum(1 for e in panel.events
                             if fb["fit_start"] <= e.t and e.t + cfg.labels.horizon_days <= fb["fit_end"])
        if n_train_events < cfg.eval.min_train_events:
            if verbose:
                print(f"\n=== {tag}SKIPPED: only {n_train_events} distress events in the fit window "
                      f"(< {cfg.eval.min_train_events}) ===")
            fold_reports.append({**fb, "skipped": True, "train_events": n_train_events})
            continue
        if verbose:
            print(f"\n=== {tag}test {fb['test_period']} | fit [{fb['fit_start']},{fb['fit_end']}) val [{fb['val_start']},{fb['val_end']}) ===")
        # Folds whose fit/validation split is identical (no new distress between
        # them) share one trained model instead of retraining an identical one.
        key = (fb["fit_start"], fb["fit_end"], fb["val_start"], fb["val_end"])
        if key not in split_cache:
            split_cache[key] = fit_split(panel, graphs, cfg, *key[1:], verbose=verbose, log_prefix=tag,
                                         fit_start=fb["fit_start"])
        elif verbose:
            print(f"    {tag}same fit/validation split as an earlier fold: reusing its trained models")
        res = split_cache[key]

        # Validation metrics + matched-FPR thresholds.
        vidx = np.asarray(res.val_ends, dtype=int)
        yv, mv = panel.labels[:, vidx].T, panel.label_mask[:, vidx].T
        report = {**fb, "train_events": n_train_events, "best_epoch": res.gnn.best_epoch, "selected_features": res.selected,
                  "selected_params": res.params, "tuning": res.tuning,
                  "n_features": int(res.fm.x.shape[-1]), "val": {}, "thresholds": {},
                  "granger_report": [asdict(r) for r in res.granger_report]}
        thresholds = {}
        for m in MODELS:
            sv = _fill_nan(res.val_scores[m], res.val_scores[m])
            report["val"][m] = {"auroc": safe_auc(yv[mv], sv[mv]), "auprc": safe_auprc(yv[mv], sv[mv]),
                                "positives": int(yv[mv].sum())}
            thresholds[m] = threshold_at_fpr(yv[mv], sv[mv], cfg.eval.alarm_fpr)
            report["thresholds"][m] = thresholds[m]

        if evaluate_test:
            tends = window_ends(fb["test_start"], fb["test_end"], seq)
            tidx = np.asarray(tends, dtype=int)
            mean, std = predict(res.gnn.model, res.fm.x, panel.labels, panel.label_mask, graphs, tends, seq,
                                cfg.train.device, mc_passes=res.gnn.model.cfg.mc_passes)
            scores = {"gnn": mean, **baseline_scores_at(res, panel, tends)}
            yt, mt = panel.labels[:, tidx].T, panel.label_mask[:, tidx].T
            report["test"] = {}
            for m in MODELS:
                s = _fill_nan(scores[m], res.val_scores[m])
                test_scores[m][:, tidx] = s.T
                alarms[m][:, tidx] = (s >= thresholds[m]).T & panel.active[:, tidx]
                # Realised false-alarm rate on the TEST negatives. Thresholds are set to
                # alarm_fpr on validation; if the score distribution shifts, the test rate
                # can differ a lot, and lead times are only comparable when it does not.
                neg = mt & (yt == 0)
                fa = float(((s >= thresholds[m]) & neg).sum() / max(neg.sum(), 1))
                report["test"][m] = {"auroc": safe_auc(yt[mt], s[mt]), "auprc": safe_auprc(yt[mt], s[mt]),
                                     "false_alarm_rate": fa}
            report["test"]["positives"] = int(yt[mt].sum())
            report["test"]["bank_days"] = int(mt.sum())
            test_std[:, tidx] = std.T
            eval_days[tidx] = True
            if verbose:
                print(f"    {tag}TEST  " + "  ".join(f"{m}: auc={report['test'][m]['auroc']:.3f}" for m in MODELS)
                      + f"  (positives={report['test']['positives']})")
        fold_reports.append(report)

    results = {"evaluation": label, "run_note": cfg.eval.run_note, "config": cfg.to_dict(),
               "folds": fold_reports, "elapsed_s": time.time() - t0}
    if evaluate_test and eval_days.any():
        results.update(_pooled_results(panel, cfg, test_scores, alarms, eval_days))
        if verbose:
            _print_summary(results)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{label}_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
        np.savez_compressed(out / f"{label}_predictions.npz", dates=panel.dates.values.astype("datetime64[ns]"),
                            tickers=np.array(panel.tickers), labels=panel.labels, label_mask=panel.label_mask,
                            eval_days=eval_days, gnn_std=test_std, **{f"score_{m}": v for m, v in test_scores.items()},
                            **{f"alarm_{m}": v for m, v in alarms.items()})
    return results


def _pooled_results(panel: Panel, cfg: Config, scores: Dict[str, np.ndarray], alarms, eval_days) -> dict:
    sel = panel.label_mask & eval_days[None, :]
    y = panel.labels[sel].astype(int)
    day = np.broadcast_to(np.arange(panel.n_steps)[None, :], sel.shape)[sel]
    pooled = {m: scores[m][sel] for m in MODELS}
    auc = block_bootstrap_ci(y, pooled, day, n_boot=cfg.eval.bootstrap_samples, block=cfg.eval.bootstrap_block_days,
                             pairs=[("gnn", m) for m in MODELS if m != "gnn"])
    leads = event_lead_times(panel.events, panel.tickers, panel.dates, alarms, eval_days,
                             cfg.eval.lead_lookback_days, cfg.eval.alarm_gap_tolerance, panel.active)
    return {
        "pooled": {"n_bank_days": int(sel.sum()), "positives": int(y.sum()), "positive_rate": float(y.mean()),
                   "auroc": auc, "auprc": {m: safe_auprc(y, pooled[m]) for m in MODELS}},
        "lead_time": {
            "events": [asdict(e) for e in leads],
            "gnn_vs_camels_composite": summarize_leads(leads, "gnn", "camels_composite"),
            "gnn_vs_camels_logit": summarize_leads(leads, "gnn", "camels_logit"),
            "gnn_vs_feature_logit": summarize_leads(leads, "gnn", "feature_logit"),
            "alarm_fpr": cfg.eval.alarm_fpr,
        },
    }


def _print_summary(r: dict) -> None:
    p = r["pooled"]
    print("\n================ WALK-FORWARD OUT-OF-SAMPLE SUMMARY ================")
    print(f"bank-days={p['n_bank_days']}  positives={p['positives']} ({p['positive_rate']:.2%})")
    for m, v in p["auroc"].items():
        extra = f"  one-sided p={v['p_value_le_0']:.3f}" if "p_value_le_0" in v else ""
        print(f"  AUROC {m:<28} {v['point']:.3f}  [95% CI {v['ci_low']:.3f}, {v['ci_high']:.3f}]{extra}")
    for m, v in p["auprc"].items():
        print(f"  AUPRC {m:<28} {v:.3f}")
    for k in ("gnn_vs_camels_composite", "gnn_vs_camels_logit"):
        s = r["lead_time"][k]
        if s.get("n_events"):
            print(f"  LEAD {k}: n={s['n_events']} mean adv={s['mean_advantage_days']:.2f}d "
                  f"CI{[round(x, 2) for x in s['advantage_ci95']]} median adv={s['median_advantage_days']:.1f}d")
