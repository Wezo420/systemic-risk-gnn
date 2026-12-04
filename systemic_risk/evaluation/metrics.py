"""
systemic_risk/evaluation/metrics.py
===================================
Evaluation metrics with uncertainty.

* AUC-ROC / AUPRC pooled over every out-of-sample bank-day, with a
  moving-block bootstrap confidence interval. Bank-days are NOT
  independent: crises cluster in time and hit many banks at once, so
  resampling individual bank-days would understate uncertainty. We
  resample contiguous blocks of DATES (all banks of a date stay together),
  following Kunsch (1989, Annals of Statistics).
* Alarm thresholds at a target false-positive rate, chosen on validation
  data. Comparing lead times only makes sense at equal false-alarm rates:
  any model can "warn earlier" by alarming more often.
* Lead time: for each distress event, the number of trading days the
  model's alarm had been continuously on before the event (short gaps
  tolerated). An event with no alarm in force just before it has lead 0
  (missed); a run already in force at the start of the look-back window
  is censored at the window length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if y.size and len(np.unique(y)) == 2 else float("nan")


def safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if y.size and len(np.unique(y)) == 2 else float("nan")


def block_bootstrap_ci(y: np.ndarray, scores: Dict[str, np.ndarray], day: np.ndarray, n_boot: int = 1000,
                       block: int = 20, seed: int = 0, alpha: float = 0.05,
                       pairs: Sequence[tuple] = ()) -> Dict[str, dict]:
    """Moving-block bootstrap over dates for AUROC of each model and of paired AUROC differences.

    y, scores[k], day: 1-D arrays over pooled bank-days; `day` is the date index of each row.
    `pairs` lists (model_a, model_b) whose AUROC difference a - b gets a CI too.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(day)
    rows_of = {d: np.where(day == d)[0] for d in uniq}
    n_days = len(uniq)
    n_blocks = int(np.ceil(n_days / block))
    boot = {k: [] for k in scores}
    boot.update({f"{a}-{b}": [] for a, b in pairs})
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n_days - block + 1), size=n_blocks)
        days = np.concatenate([uniq[s:s + block] for s in starts])[:n_days]
        idx = np.concatenate([rows_of[d] for d in days])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs = {k: roc_auc_score(yb, s[idx]) for k, s in scores.items()}
        for k, v in aucs.items():
            boot[k].append(v)
        for a, b in pairs:
            boot[f"{a}-{b}"].append(aucs[a] - aucs[b])
    out = {}
    for k, vals in boot.items():
        vals = np.asarray(vals)
        point = safe_auc(y, scores[k]) if k in scores else safe_auc(y, scores[k.split("-")[0]]) - safe_auc(y, scores[k.split("-")[1]])
        out[k] = {"point": float(point),
                  "ci_low": float(np.quantile(vals, alpha / 2)) if vals.size else float("nan"),
                  "ci_high": float(np.quantile(vals, 1 - alpha / 2)) if vals.size else float("nan"),
                  "n_boot": int(vals.size)}
        if "-" in k and vals.size:
            out[k]["p_value_le_0"] = float((vals <= 0).mean())   # one-sided bootstrap p-value
    return out


def threshold_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    """Score threshold whose false-positive rate on (y, s) is ~fpr (alarm when s >= threshold)."""
    neg = s[(y == 0) & np.isfinite(s)]
    if neg.size == 0:
        return float("inf")
    return float(np.quantile(neg, 1.0 - fpr))


def alarm_run_start(alarm: np.ndarray, t_event: int, lookback: int, gap: int) -> Optional[int]:
    """Start index of the alarm run in force just before t_event (None if no alarm within `gap` days).

    alarm: 1-D bool over time for one bank. The run may contain gaps of at most `gap` days.
    """
    lo = max(0, t_event - lookback)
    last = None
    for t in range(t_event - 1, max(lo, t_event - 1 - gap) - 1, -1):
        if alarm[t]:
            last = t
            break
    if last is None:
        return None
    start, quiet = last, 0
    for t in range(last - 1, lo - 1, -1):
        if alarm[t]:
            start, quiet = t, 0
        else:
            quiet += 1
            if quiet > gap:
                break
    return start


@dataclass
class EventLead:
    node: int
    ticker: str
    t_event: int
    date: str
    kind: str
    leads: Dict[str, int]          # model -> lead in trading days (0 = missed)


def event_lead_times(events, tickers, dates, alarms: Dict[str, np.ndarray], eval_mask_days: np.ndarray,
                     lookback: int, gap: int, active: np.ndarray, min_active_before: int = 20) -> List[EventLead]:
    """Lead time of every model for every event that falls on an evaluated day.

    alarms[model]: [N, T] bool (False where the model was not evaluated).
    eval_mask_days: [T] bool, the out-of-sample days. Events need the bank
    to have been active for `min_active_before` days so there was a chance to warn.
    """
    out = []
    for ev in events:
        if not (0 <= ev.t < len(dates)) or not eval_mask_days[ev.t]:
            continue
        lo = max(0, ev.t - lookback)
        if active[ev.node, max(0, ev.t - min_active_before):ev.t].sum() < min_active_before:
            continue
        if not eval_mask_days[lo:ev.t].all():
            continue  # look-back window must be fully out-of-sample for every model
        leads = {}
        for name, al in alarms.items():
            start = alarm_run_start(al[ev.node], ev.t, lookback, gap)
            leads[name] = 0 if start is None else int(ev.t - start)
        out.append(EventLead(ev.node, tickers[ev.node], ev.t, str(dates[ev.t].date()), ev.kind, leads))
    return out


def summarize_leads(leads: List[EventLead], model_a: str, model_b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean/median lead per model, detection rates and paired advantage a - b with bootstrap CI."""
    if not leads:
        return {"n_events": 0}
    la = np.array([e.leads[model_a] for e in leads], dtype=float)
    lb = np.array([e.leads[model_b] for e in leads], dtype=float)
    diff = la - lb
    rng = np.random.default_rng(seed)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
    return {
        "n_events": int(len(leads)),
        f"{model_a}_mean_lead": float(la.mean()), f"{model_b}_mean_lead": float(lb.mean()),
        f"{model_a}_median_lead": float(np.median(la)), f"{model_b}_median_lead": float(np.median(lb)),
        f"{model_a}_detection_rate": float((la > 0).mean()), f"{model_b}_detection_rate": float((lb > 0).mean()),
        "mean_advantage_days": float(diff.mean()), "median_advantage_days": float(np.median(diff)),
        "advantage_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "share_events_a_earlier": float((diff > 0).mean()),
        "share_events_tied": float((diff == 0).mean()),
        "mean_advantage_when_both_detect": float(diff[(la > 0) & (lb > 0)].mean()) if ((la > 0) & (lb > 0)).any() else float("nan"),
    }
