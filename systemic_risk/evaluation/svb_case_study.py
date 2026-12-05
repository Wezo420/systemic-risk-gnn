"""
systemic_risk/evaluation/svb_case_study.py
==========================================
Retrospective, out-of-sample validation on the Silicon Valley Bank
collapse (FDIC closure: Friday 10 March 2023).

Protocol (all choices fixed before looking at the 2023 window)
-------------------------------------------------------------
1. Train (and select hyper-parameters on a validation slice, exactly as in
   each walk-forward fold) on data strictly before the evaluation window, with an embargo
   of `horizon` days so that no training label "sees" 2023. Training
   history includes the 2008-09 crisis, the 2010 failures and the 2020
   COVID crash, so the model learns what distress build-ups look like
   from EARLIER episodes, not from SVB itself.
2. Calibrate every model's alarm threshold on the validation slice at the
   same false-positive rate (EvalConfig.alarm_fpr).
3. Score every trading day from `eval_start` to the last trading day
   before the closure with:
     * the GNN's Monte Carlo Dropout predictive distribution for SVB
       (mean, std, 90% interval);
     * the GAT attention-shift detector (evaluation/attention_shift.py),
       calibrated on the calm days just before the window;
     * the CAMELS composite trigger and the CAMELS logit, on call-report
       data as published at the time (Q4-2022 reports become usable 45
       days after 31 Dec 2022).
4. Report the first sustained alarm of each signal and its lead time in
   trading and calendar days, whatever it turns out to be.

Outputs: outputs/svb_case_study/{svb_results.json, svb_trajectory.csv, svb_trajectory.png}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from systemic_risk.config import Config
from systemic_risk.data.panel import BARS_PER_DAY, Panel
from systemic_risk.evaluation.attention_shift import detect_shift
from systemic_risk.evaluation.walk_forward import split_indices
from systemic_risk.evaluation.metrics import alarm_run_start, safe_auc, threshold_at_fpr
from systemic_risk.graph.snapshots import SnapshotGraphs, make_batch, window_ends
from systemic_risk.models.gat_gru import MCDropoutPredictor
from systemic_risk.training.pipeline import baseline_scores_at, fit_split, load_or_build_graphs
from systemic_risk.training.trainer import attention_at


def _lead(alarm: np.ndarray, t_fail: int, lookback: int, gap: int) -> Optional[int]:
    start = alarm_run_start(alarm, t_fail, lookback, gap)
    return None if start is None else start


def run_svb_case_study(panel: Panel, cfg: Config, out_dir: str = "outputs/svb_case_study", verbose: bool = True) -> dict:
    cs, ev = cfg.case_study, cfg.eval
    bpd = BARS_PER_DAY[panel.frequency]
    emb = ev.embargo_days * bpd
    node = panel.tickers.index(cs.target_ticker)
    eval_lo = panel.date_index(cs.eval_start)
    eval_hi = panel.date_index(cs.eval_end) + 1                  # inclusive of eval_end
    t_fail = panel.date_index(cs.failure_date)                   # first trading day on/after the closure

    # Same event-based validation placement as every walk-forward fold.
    fit_end, val_start, pre_end = split_indices(panel, cfg, eval_lo)
    if verbose:
        print(f"SVB case study: fit through {panel.dates[fit_end - 1].date()}, validate "
              f"{panel.dates[val_start].date()}..{panel.dates[pre_end - 1].date()}, evaluate "
              f"{panel.dates[eval_lo].date()}..{panel.dates[eval_hi - 1].date()}")

    graphs = SnapshotGraphs(load_or_build_graphs(panel, cfg, verbose), panel.active)
    res = fit_split(panel, graphs, cfg, fit_end, val_start, pre_end, verbose=verbose, log_prefix="svb ")
    seq = cfg.train.sequence_length

    # ---- thresholds at matched validation FPR ------------------------------
    vidx = np.asarray(res.val_ends, dtype=int)
    yv, mv = panel.labels[:, vidx].T, panel.label_mask[:, vidx].T
    thresholds = {m: threshold_at_fpr(yv[mv], np.nan_to_num(s[mv], nan=np.nanmedian(s)), ev.alarm_fpr)
                  for m, s in res.val_scores.items()}

    # ---- MC-Dropout trajectory over the evaluation window ----------------------
    ends = window_ends(eval_lo, eval_hi, seq)
    predictor = MCDropoutPredictor(res.gnn.model, passes=cfg.model.mc_passes)
    samples = []
    for k in range(0, len(ends), 32):
        b = make_batch(res.fm.x, panel.labels, panel.label_mask, graphs, ends[k:k + 32], seq).to(cfg.train.device)
        samples.append(predictor.sample(b.x, b.edge_index).cpu().numpy())    # [P, B, N]
    samples = np.concatenate(samples, axis=1)                                # [P, T_eval, N]
    mean_all = samples.mean(0)                                               # [T_eval, N]
    svb = samples[:, :, node]
    traj = pd.DataFrame({
        "date": [panel.dates[t].date() for t in ends],
        "p_mean": svb.mean(0), "p_std": svb.std(0),
        "p_q05": np.quantile(svb, 0.05, axis=0), "p_q95": np.quantile(svb, 0.95, axis=0),
        "label": panel.labels[node, ends],
    })
    base_scores = baseline_scores_at(res, panel, ends)
    for m, s in base_scores.items():
        traj[m] = s[:, node]

    # ---- alarms & lead times ----------------------------------------------------
    lookback = len(ends)
    full_alarm = {}
    out_models = {}
    for m, series in {"gnn": traj["p_mean"].to_numpy(), **{k: traj[k].to_numpy() for k in base_scores}}.items():
        alarm = np.zeros(panel.n_steps, dtype=bool)
        alarm[np.asarray(ends)] = np.nan_to_num(series, nan=-np.inf) >= thresholds[m]
        full_alarm[m] = alarm
        start = _lead(alarm, t_fail, lookback, ev.alarm_gap_tolerance)
        first_cross = next((t for t in ends if alarm[t]), None)
        out_models[m] = {
            "threshold": thresholds[m],
            "first_crossing_date": str(panel.dates[first_cross].date()) if first_cross is not None else None,
            "sustained_alarm_start": str(panel.dates[start].date()) if start is not None else None,
            "lead_trading_days": int(t_fail - start) if start is not None else 0,
            "lead_calendar_days": int((pd.Timestamp(cs.failure_date) - panel.dates[start]).days) if start is not None else 0,
        }
        traj[f"alarm_{m}"] = alarm[np.asarray(ends)]

    # ---- attention-shift detection ---------------------------------------------------
    base_ends = window_ends(max(seq - 1, eval_lo - emb - cs.attention_baseline_days * bpd), eval_lo - emb, seq)
    base_att = attention_at(res.gnn.model, res.fm.x, panel.labels, panel.label_mask, graphs, base_ends, seq, cfg.train.device)
    eval_att = attention_at(res.gnn.model, res.fm.x, panel.labels, panel.label_mask, graphs, ends, seq, cfg.train.device)
    eval_dates = [str(panel.dates[t].date()) for t in ends]
    shift = detect_shift(base_att, eval_att, eval_dates, node, cs.attention_z_threshold, cs.attention_min_consecutive)
    traj["att_z_max_weight"], traj["att_z_entropy_drop"], traj["att_z_neighbor_share"] = shift.z_max, shift.z_entropy, shift.z_share
    traj["att_flag"] = shift.flags
    att_out = {"rule": shift.rule, "first_shift_date": shift.first_shift_date}
    if shift.first_shift_index is not None:
        t_shift = ends[shift.first_shift_index]
        st = shift.stats[shift.first_shift_index]
        att_out.update({
            "lead_trading_days": int(t_fail - t_shift),
            "lead_calendar_days": int((pd.Timestamp(cs.failure_date) - panel.dates[t_shift]).days),
            "top_parents_at_shift": [(panel.tickers[p], w) for p, w in st.top_parents],
        })
    # Empirical false-alarm rate: same detector on every other active, non-distressed bank.
    flagged, tested = [], 0
    for j in range(panel.n_nodes):
        if j == node or not panel.active[j, eval_lo:eval_hi].all() or panel.labels[j, eval_lo:eval_hi].any():
            continue
        tested += 1
        if detect_shift(base_att, eval_att, eval_dates, j, cs.attention_z_threshold,
                        cs.attention_min_consecutive).first_shift_index is not None:
            flagged.append(panel.tickers[j])
    att_out["control_banks_tested"] = tested
    att_out["control_banks_flagged"] = flagged
    att_out["control_false_alarm_rate"] = (len(flagged) / tested) if tested else None

    # ---- cross-sectional ranking of SVB on each day --------------------------------
    active_eval = panel.active[:, ends].T
    rank = [int((mean_all[k][active_eval[k]] > mean_all[k, node]).sum()) + 1 for k in range(len(ends))]
    traj["gnn_rank_among_active"] = rank

    results = {
        "target": cs.target_ticker, "failure_date": cs.failure_date, "output_dir": str(out_dir),
        "run_note": ev.run_note,
        "graph_spec": {k: getattr(cfg.granger, k) for k in ("edge_sampling_days", "edge_window_days", "edge_lag",
                                                            "edge_alpha", "edge_fdr", "max_parents")},
        "train_window": f"{panel.dates[0].date()}..{panel.dates[fit_end - 1].date()}",
        "eval_window": f"{eval_dates[0]}..{eval_dates[-1]}",
        "alarm_fpr": ev.alarm_fpr, "mc_passes": cfg.model.mc_passes,
        "selected_features": res.selected, "best_epoch": res.gnn.best_epoch,
        "selected_params": res.params, "tuning": res.tuning,
        "models": out_models, "attention_shift": att_out,
        "eval_window_auc_all_banks": safe_auc(panel.labels[:, ends].T[panel.label_mask[:, ends].T],
                                              mean_all[panel.label_mask[:, ends].T]),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj.to_csv(out / "svb_trajectory.csv", index=False)
    (out / "svb_results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    _plot(traj, thresholds, cs, out / "svb_trajectory.png")
    if verbose:
        _print(results, traj)
    return results


def _plot(traj: pd.DataFrame, thresholds: dict, cs, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.to_datetime(traj["date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.fill_between(d, traj["p_q05"], traj["p_q95"], alpha=0.25, label="MC Dropout 90% interval")
    ax1.plot(d, traj["p_mean"], lw=2, label="GNN P(distress) - MC mean")
    ax1.axhline(thresholds["gnn"], ls="--", lw=1, color="k", label=f"GNN alarm threshold")
    ax1.axvline(pd.Timestamp(cs.failure_date), color="red", lw=1.5, label="FDIC closure (2023-03-10)")
    ax1.set_ylabel("probability")
    ax1.set_title(f"{cs.target_ticker}: out-of-sample risk trajectory before failure")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.plot(d, traj["att_z_max_weight"], label="z(max attention weight)")
    ax2.plot(d, traj["att_z_entropy_drop"], label="z(entropy drop)")
    ax2.plot(d, traj["att_z_neighbor_share"], label="z(neighbour share)", alpha=0.7)
    ax2.axhline(cs.attention_z_threshold, ls="--", lw=1, color="k")
    ax2.axvline(pd.Timestamp(cs.failure_date), color="red", lw=1.5)
    ax2.set_ylabel("attention z-score")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print(r: dict, traj: pd.DataFrame) -> None:
    print("\n================ SVB CASE STUDY ================")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(traj[["date", "p_mean", "p_q05", "p_q95", "camels_composite", "camels_logit", "alarm_gnn",
                    "att_flag", "gnn_rank_among_active"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for m, v in r["models"].items():
        print(f"  {m:<18} first crossing={v['first_crossing_date']}  sustained alarm from={v['sustained_alarm_start']}"
              f"  lead={v['lead_trading_days']} trading / {v['lead_calendar_days']} calendar days")
    a = r["attention_shift"]
    print(f"  attention shift ({a['rule']}): first={a['first_shift_date']} lead={a.get('lead_trading_days')} trading /"
          f" {a.get('lead_calendar_days')} calendar days; control false-alarm rate={a['control_false_alarm_rate']}")
