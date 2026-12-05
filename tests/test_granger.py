"""Granger causality: correctness vs statsmodels, FDR control, edge recovery, feature screening."""

import numpy as np
import pytest

from systemic_risk.config import GrangerConfig
from systemic_risk.features.granger import (benjamini_hochberg, dumitrescu_hurlin, edges_from_pvalues,
                                            granger_f_test, pairwise_granger_pvalues, screen_features)


def _lead_lag(n=600, beta=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.2 * y[t - 1] + beta * x[t - 1] + rng.normal()
    return x, y


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_f_test_matches_statsmodels(lag):
    sm = pytest.importorskip("statsmodels.tsa.stattools")
    x, y = _lead_lag(beta=0.1)
    f, p, _ = granger_f_test(y, x, lag, min_obs=10)
    # statsmodels >= 0.15 removed the (previously deprecated) `verbose` argument.
    import inspect
    kw = {"verbose": False} if "verbose" in inspect.signature(sm.grangercausalitytests).parameters else {}
    ref = sm.grangercausalitytests(np.column_stack([y, x]), maxlag=[lag], **kw)[lag][0]["ssr_ftest"]
    assert f == pytest.approx(ref[0], rel=1e-8)
    assert p == pytest.approx(ref[1], rel=1e-6, abs=1e-12)


def test_f_test_detects_direction():
    x, y = _lead_lag()
    assert granger_f_test(y, x, 1)[1] < 1e-6          # x -> y
    assert granger_f_test(x, y, 1)[1] > 0.01          # y does not cause x


def test_f_test_handles_nans_and_short_series():
    x, y = _lead_lag(n=100)
    x[10:20] = np.nan
    f, p, n = granger_f_test(y, x, 1, min_obs=10)
    assert np.isfinite(p) and n < 99
    assert np.isnan(granger_f_test(y[:5], x[:5], 2)[1])


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # Classic worked example: at q=0.05 only the first two survive.
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8


def test_edges_recover_planted_contagion():
    rng = np.random.default_rng(3)
    n, t = 6, 400
    r = rng.normal(0, 1, (n, t))
    r[3, 1:] += 0.7 * r[0, :-1]                      # bank 0 -> bank 3
    r[4, 1:] += 0.7 * r[1, :-1]                      # bank 1 -> bank 4
    adj = edges_from_pvalues(pairwise_granger_pvalues(r, 1, 30), GrangerConfig())
    assert adj[0, 3] and adj[1, 4]
    assert adj.sum() <= 4                             # FDR keeps false edges rare
    assert not adj.diagonal().any()


def test_in_degree_cap():
    rng = np.random.default_rng(0)
    common = rng.normal(size=300)
    r = rng.normal(size=(12, 300))
    r[0, 1:] += 0.9 * r[1:, :-1].sum(0) / 3           # bank 0 driven by everyone
    cfg = GrangerConfig(max_parents=3)
    adj = edges_from_pvalues(pairwise_granger_pvalues(r, 1, 30), cfg)
    assert adj[:, 0].sum() <= 3
    del common


def test_dumitrescu_hurlin_panel_test():
    rng = np.random.default_rng(1)
    n, t = 8, 500
    x = rng.normal(size=(n, t))
    y_level = np.zeros((n, t))
    for s in range(1, t):
        y_level[:, s] = y_level[:, s - 1] + 0.5 * x[:, s - 2 if s >= 2 else 0] + rng.normal(size=n)
    z, p, nb = dumitrescu_hurlin(x, y_level, lag=2, sample_every=1, min_obs=40)
    assert nb == n and p < 1e-6
    z0, p0, _ = dumitrescu_hurlin(rng.normal(size=(n, t)), y_level, lag=2, sample_every=1, min_obs=40)
    assert p0 > 0.01


def test_screen_uses_training_slice_and_keeps_pillar_minimum(panel, cfg):
    sel, report = screen_features(panel.pillars, panel.feature_names, panel.distress_proxy, slice(0, 500), cfg.granger)
    assert set(sel) == {"capital", "market", "macro", "sentiment"}
    assert all(len(v) >= cfg.granger.min_features_per_pillar for v in sel.values())
    assert len(report) == sum(len(v) for v in panel.feature_names.values())
    # The screen must not depend on data after the training slice.
    pillars2 = {k: v.copy() for k, v in panel.pillars.items()}
    pillars2["market"][:, 600:] = 0.0
    sel2, _ = screen_features(pillars2, panel.feature_names, panel.distress_proxy, slice(0, 500), cfg.granger)
    assert sel2 == sel


def test_aggregate_returns_weekly_blocks_aligned_to_end():
    from systemic_risk.features.granger import aggregate_returns
    r = np.arange(12, dtype=float)[None, :].repeat(2, 0)
    r[1, 3] = np.nan
    w = aggregate_returns(r, 5)                       # 12 bars -> 2 full weeks, first 2 bars dropped
    assert w.shape == (2, 2)
    assert w[0].tolist() == [sum(range(2, 7)), sum(range(7, 12))]
    assert np.isnan(w[1, 0]) and w[1, 1] == sum(range(7, 12))   # incomplete week stays missing
    assert aggregate_returns(r, 1) is r


def test_weekly_graph_only_uses_past_returns():
    from systemic_risk.features.granger import dynamic_granger_graphs
    rng = np.random.default_rng(0)
    returns = rng.normal(size=(4, 900)) * 0.01
    cfg = GrangerConfig(edge_sampling_days=5, edge_window_days=400, edge_fdr=False, edge_recompute_days=100)
    base = dynamic_granger_graphs(returns, cfg)
    future = returns.copy()
    future[:, 600:] = rng.normal(size=(4, 300))      # change only the future
    alt = dynamic_granger_graphs(future, cfg)
    for a, b in zip(base, alt):
        if a.start <= 600:
            assert np.array_equal(np.nan_to_num(a.pvalues, nan=-1), np.nan_to_num(b.pvalues, nan=-1))
