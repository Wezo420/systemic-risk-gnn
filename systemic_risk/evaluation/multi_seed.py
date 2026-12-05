"""
systemic_risk/evaluation/multi_seed.py
======================================
Seed-robustness analysis: how much do the reported numbers move when only
the GNN's random seed changes?

For every seed in the list, the whole pipeline is re-run with otherwise
identical settings:
  * walk-forward benchmark 2009-2024 (nested tuning, MC Dropout, lead times);
  * 2007-09 crisis hold-out;
  * SVB case study.
The seed controls weight initialisation, mini-batch order and dropout masks.
The Granger graphs, feature screen and CAMELS / logit baselines are
deterministic, so only the GNN's numbers vary.

This is a robustness check, NOT a selection step: nothing is chosen across
seeds, every seed is reported, and the summary gives the mean, standard
deviation and range. The pre-registered headline numbers stay those of the
default seed (TrainConfig.seed = 42); re-running seed 42 also shows how far
GPU non-determinism alone moves them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from systemic_risk.config import Config
from systemic_risk.data.panel import Panel

FOLDS = {"2009-07-01": "fold_2009_10", "2019-01-02": "fold_2019_20", "2023-01-03": "fold_2023_24"}


def _seed_summary(wf: dict, h08: dict, svb: dict, svb_dir: Path) -> Dict[str, float]:
    """Flatten the numbers that are quoted in the README into one row."""
    row: Dict[str, float] = {}
    p = wf["pooled"]
    for m in ("gnn", "camels_composite", "camels_logit", "feature_logit"):
        row[f"pooled_auc_{m}"] = p["auroc"][m]["point"]
    row["pooled_auprc_gnn"] = p["auprc"]["gnn"]
    row["pooled_auc_gnn_minus_camels_logit"] = p["auroc"]["gnn-camels_logit"]["point"]
    for f in wf["folds"]:
        key = FOLDS.get(f.get("test_period", "")[:10])
        if key and "test" in f:
            row[f"{key}_auc_gnn"] = f["test"]["gnn"]["auroc"]
            row[f"{key}_false_alarm_rate_gnn"] = f["test"]["gnn"]["false_alarm_rate"]
    lt = wf["lead_time"]
    row["lead_adv_vs_composite_days"] = lt["gnn_vs_camels_composite"]["mean_advantage_days"]
    row["lead_adv_vs_logit_days"] = lt["gnn_vs_camels_logit"]["mean_advantage_days"]
    row["events_warned_gnn"] = sum(1 for e in lt["events"] if e["leads"]["gnn"] > 0)
    row["n_events"] = len(lt["events"])

    hp = h08["pooled"]
    row["holdout_2008_auc_gnn"] = hp["auroc"]["gnn"]["point"]
    row["holdout_2008_auc_gnn_minus_camels_logit"] = hp["auroc"]["gnn-camels_logit"]["point"]
    row["holdout_2008_auc_gnn_minus_camels_composite"] = hp["auroc"]["gnn-camels_composite"]["point"]

    traj = pd.read_csv(svb_dir / "svb_trajectory.csv")
    rank = traj["gnn_rank_among_active"]
    row["svb_rank_last_day"] = int(rank.iloc[-1])
    row["svb_top5_share"] = float((rank <= 5).mean())
    row["svb_p_mean_last_day"] = float(traj["p_mean"].iloc[-1])
    row["svb_gnn_alarm_lead_trading_days"] = svb["models"]["gnn"]["lead_trading_days"]
    row["svb_attention_shift_detected"] = int(bool(svb["attention_shift"].get("first_shift_date")))
    return row


def run_multi_seed(panel: Panel, cfg: Config, seeds: List[int], out_dir: str, verbose: bool = True) -> dict:
    """Run walk-forward + 2007-09 hold-out + SVB for every seed; resumable (finished seeds are reused)."""
    from systemic_risk.evaluation.svb_case_study import run_svb_case_study
    from systemic_risk.evaluation.walk_forward import holdout_boundaries, run_walk_forward

    out = Path(out_dir)
    rows = []
    for seed in seeds:
        sdir = out / f"seed_{seed}"
        done = sdir / "summary.json"
        if done.exists():
            rows.append(json.loads(done.read_text(encoding="utf-8")))
            if verbose:
                print(f"seed {seed}: already done, reusing {done}")
            continue
        c = copy.deepcopy(cfg)
        c.train.seed = seed
        if verbose:
            print(f"\n################ seed {seed} ################")
        wf = run_walk_forward(panel, c, out_dir=str(sdir / "walk_forward"), verbose=verbose)
        h08 = run_walk_forward(panel, c, out_dir=str(sdir / "crisis_2008"), fold_specs=holdout_boundaries(panel, c),
                               label="crisis_2008", verbose=verbose)
        svb = run_svb_case_study(panel, c, out_dir=str(sdir / "svb_case_study"), verbose=verbose)
        row = {"seed": seed, **_seed_summary(wf, h08, svb, sdir / "svb_case_study")}
        sdir.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(row, indent=1, default=float), encoding="utf-8")
        rows.append(row)

    summary = summarize(rows)
    result = {"run_note": cfg.eval.run_note, "seeds": seeds, "per_seed": rows, "summary": summary}
    out.mkdir(parents=True, exist_ok=True)
    (out / "multi_seed_results.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    (out / "multi_seed_summary.md").write_text(to_markdown(rows, summary), encoding="utf-8")
    if verbose:
        print("\n" + to_markdown(rows, summary))
    return result


def summarize(rows: List[dict]) -> Dict[str, dict]:
    """Mean, sample standard deviation, min and max of every numeric column across seeds."""
    df = pd.DataFrame(rows).drop(columns=["seed"])
    return {c: {"mean": float(df[c].mean()), "std": float(df[c].std(ddof=1)) if len(df) > 1 else 0.0,
                "min": float(df[c].min()), "max": float(df[c].max())} for c in df.columns}


def to_markdown(rows: List[dict], summary: Dict[str, dict], keys: Optional[List[str]] = None) -> str:
    keys = keys or list(summary)
    lines = [f"Seeds: {', '.join(str(r['seed']) for r in rows)}", "",
             "| Metric | Mean | Std | Min | Max |", "|---|---|---|---|---|"]
    for k in keys:
        s = summary[k]
        lines.append(f"| {k} | {s['mean']:.3f} | {s['std']:.3f} | {s['min']:.3f} | {s['max']:.3f} |")
    return "\n".join(lines) + "\n"
