"""Metrics, thresholds, lead times, baselines, attention-shift detection."""

import numpy as np
import pandas as pd

from systemic_risk.data.labels import DistressEvent
from systemic_risk.evaluation.attention_shift import detect_shift, node_attention_stats
from systemic_risk.evaluation.metrics import (alarm_run_start, block_bootstrap_ci, event_lead_times,
                                              summarize_leads, threshold_at_fpr)
from systemic_risk.models.camels import CamelsCompositeTrigger, CamelsLogit


def test_threshold_matches_target_fpr():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10000), np.ones(100)]
    s = np.r_[rng.normal(size=10000), rng.normal(2, 1, 100)]
    thr = threshold_at_fpr(y, s, 0.05)
    assert abs((s[y == 0] >= thr).mean() - 0.05) < 0.005


def test_alarm_run_start_with_gaps():
    a = np.zeros(50, bool)
    a[30:38] = True; a[39:45] = True                   # gap of 1 day tolerated
    assert alarm_run_start(a, 45, lookback=40, gap=2) == 30
    assert alarm_run_start(a, 49, lookback=40, gap=2) is None   # alarm ended 4 days before
    a2 = np.zeros(50, bool); a2[:45] = True
    assert alarm_run_start(a2, 45, lookback=20, gap=2) == 25     # censored at look-back


def test_lead_times_and_advantage():
    t = 100
    dates = pd.bdate_range("2020-01-01", periods=t)
    active = np.ones((2, t), bool)
    ev = [DistressEvent(0, 80, "crash"), DistressEvent(1, 90, "failure")]
    a = np.zeros((2, t), bool); b = np.zeros((2, t), bool)
    a[0, 70:80] = True; b[0, 76:80] = True              # model a warns 10d ahead, b 4d
    a[1, 85:90] = True                                  # b misses event 2
    leads = event_lead_times(ev, ["A", "B"], dates, {"a": a, "b": b}, np.ones(t, bool), 60, 2, active)
    assert [e.leads for e in leads] == [{"a": 10, "b": 4}, {"a": 5, "b": 0}]
    s = summarize_leads(leads, "a", "b", n_boot=200)
    assert s["mean_advantage_days"] == 5.5 and s["b_detection_rate"] == 0.5


def test_block_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(300), 10)
    y = (rng.random(3000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.5, 3000)
    out = block_bootstrap_ci(y, {"good": good, "rand": rng.random(3000)}, day, n_boot=200, block=20,
                             pairs=[("good", "rand")])
    assert out["good"]["ci_low"] <= out["good"]["point"] <= out["good"]["ci_high"]
    assert out["good-rand"]["ci_low"] > 0


def test_camels_baselines(panel):
    comp = CamelsCompositeTrigger().fit(panel, slice(0, 500))
    s = comp.score(panel)
    assert s.shape == panel.labels.shape
    logit = CamelsLogit().fit(panel, slice(0, 600))
    p = logit.score(panel)
    assert ((p >= 0) & (p <= 1)).all()


def test_attention_shift_detects_concentration():
    def snap(weights):                                  # node 0 receives from self + parents 1..k
        k = len(weights)
        ei = np.array([list(range(k)), [0] * k])
        return ei, np.array(weights)[:, None]
    rng = np.random.default_rng(0)
    base = [snap(list(rng.dirichlet([20] * 5))) for _ in range(40)]
    calm = [snap(list(rng.dirichlet([20] * 5))) for _ in range(10)]
    shock = [snap([0.1, 0.75, 0.05, 0.05, 0.05]) for _ in range(5)]
    res = detect_shift(base, calm + shock, [str(i) for i in range(15)], node=0, z_threshold=2.0, min_consecutive=2)
    assert res.rule == "concentration" and res.first_shift_index == 10
    st = node_attention_stats(*shock[0], node=0)
    assert st.top_parents[0][0] == 1 and st.n_parents == 4
