"""Whole pipeline on a synthetic panel: walk-forward + leakage-safe fold boundaries."""

import numpy as np

from systemic_risk.evaluation.walk_forward import fold_boundaries, run_walk_forward


def _small(cfg, panel):
    d = panel.dates
    cfg.eval.test_starts = (str(d[700].date()), str(d[800].date()))
    cfg.eval.test_end = str(d[-1].date())
    cfg.eval.bootstrap_samples = 50
    cfg.eval.tuning_grid = ({}, {"model.dropout": 0.3})
    cfg.eval.min_train_events = 1
    cfg.eval.val_events = 1
    cfg.train.epochs = 2
    cfg.train.sequence_length = 8
    cfg.model.mc_passes = 3
    cfg.model.gat_hidden = cfg.model.gru_hidden = cfg.model.mlp_hidden = 8
    cfg.granger.edge_window_days = 120
    return cfg


def test_fold_boundaries_have_embargo(panel, cfg):
    _small(cfg, panel)
    h = cfg.labels.horizon_days
    for fb in fold_boundaries(panel, cfg):
        assert fb["fit_end"] + h <= fb["val_start"]       # training labels end before validation
        assert fb["val_end"] + h <= fb["test_start"]      # validation labels end before the test
        assert fb["test_start"] < fb["test_end"]


def test_walk_forward_runs(panel, cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.data, "cache_dir", str(tmp_path))
    _small(cfg, panel)
    res = run_walk_forward(panel, cfg, out_dir=str(tmp_path / "wf"), verbose=False)
    evaluated = [f for f in res["folds"] if not f.get("skipped")]
    assert len(res["folds"]) == 2 and evaluated
    assert all(len(f["tuning"]) == 2 for f in evaluated)
    assert set(res["pooled"]["auroc"]) >= {"gnn", "camels_composite", "camels_logit", "feature_logit",
                                           "gnn-camels_composite"}
    assert 0.0 <= res["pooled"]["auroc"]["gnn"]["point"] <= 1.0
    assert (tmp_path / "wf" / "walk_forward_results.json").exists()
    z = np.load(tmp_path / "wf" / "walk_forward_predictions.npz")
    assert np.isfinite(z["score_gnn"][:, z["eval_days"]]).all()


def test_fold_without_training_events_is_skipped(panel, cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(cfg.data, "cache_dir", str(tmp_path))
    _small(cfg, panel)
    cfg.eval.min_train_events = 10_000
    res = run_walk_forward(panel, cfg, verbose=False)
    assert all(f.get("skipped") for f in res["folds"]) and "pooled" not in res


def test_case_study_runs_on_synthetic_failure(panel, cfg, tmp_path, monkeypatch):
    """The SVB case-study code path, pointed at a synthetic bank that fails."""
    from systemic_risk.evaluation.svb_case_study import run_svb_case_study
    monkeypatch.setattr(cfg.data, "cache_dir", str(tmp_path))
    _small(cfg, panel)
    i = max((k for k, f in enumerate(panel.failure_dates) if f), key=lambda k: panel.failure_dates[k])
    t_fail = panel.date_index(panel.failure_dates[i])
    cs = cfg.case_study
    cs.target_ticker, cs.failure_date = panel.tickers[i], panel.failure_dates[i]
    cs.eval_start, cs.eval_end = str(panel.dates[t_fail - 40].date()), str(panel.dates[t_fail - 1].date())
    cs.attention_baseline_days = 30
    res = run_svb_case_study(panel, cfg, out_dir=str(tmp_path / "cs"), verbose=True)
    assert set(res["models"]) == {"gnn", "camels_composite", "camels_logit", "feature_logit"}
    assert res["attention_shift"]["rule"] in {"concentration", "neighbor_share"}
    for f in ("svb_results.json", "svb_trajectory.csv", "svb_trajectory.png"):
        assert (tmp_path / "cs" / f).exists()
