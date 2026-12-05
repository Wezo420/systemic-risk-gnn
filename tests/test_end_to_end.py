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


def test_crisis_holdout_trains_after_test_with_purge(panel, cfg, tmp_path, monkeypatch):
    """2008-style hold-out: test span first, training strictly after it with a purge gap."""
    from systemic_risk.evaluation.walk_forward import holdout_boundaries
    monkeypatch.setattr(cfg.data, "cache_dir", str(tmp_path))
    _small(cfg, panel)
    d = panel.dates
    cfg.eval.crisis_holdout = (str(d[400].date()), str(d[560].date()))   # synthetic event at t=488
    (fb,) = holdout_boundaries(panel, cfg)
    h, seq = cfg.labels.horizon_days, cfg.train.sequence_length
    assert fb["test_end"] + h + seq <= fb["fit_start"]      # no training input/label touches the test span
    assert fb["fit_start"] < fb["fit_end"] and fb["fit_end"] + h <= fb["val_start"]
    assert fb["val_end"] <= panel.n_steps
    res = run_walk_forward(panel, cfg, out_dir=str(tmp_path / "h"), fold_specs=[fb], label="crisis_2008",
                           verbose=False)
    assert res["evaluation"] == "crisis_2008" and not res["folds"][0].get("skipped")
    assert 0.0 <= res["pooled"]["auroc"]["gnn"]["point"] <= 1.0
    assert (tmp_path / "h" / "crisis_2008_results.json").exists()
    z = np.load(tmp_path / "h" / "crisis_2008_predictions.npz")
    assert z["eval_days"][400:561].all() and not z["eval_days"][561:].any()


def test_posthoc_flag_redirects_output_and_labels_run():
    from systemic_risk import cli
    seen = {}
    def fake(args):
        cfg = cli.get_config()
        cli._apply_overrides(cfg, args)
        seen.update(out=args.out, note=cfg.eval.run_note, s=cfg.granger.edge_sampling_days)
    cli_args = ["walk-forward", "--posthoc-weekly-graph"]
    import argparse
    orig = argparse.ArgumentParser.parse_args
    def patched(self, argv=None, ns=None):
        a = orig(self, argv, ns)
        a.func = fake
        return a
    argparse.ArgumentParser.parse_args = patched
    try:
        cli.main(cli_args)
    finally:
        argparse.ArgumentParser.parse_args = orig
    assert seen["s"] == 5 and seen["note"].startswith("POST-HOC")
    assert "posthoc_weekly_graph" in seen["out"].replace("\\", "/")


def test_multi_seed_reports_every_seed(panel, cfg, tmp_path, monkeypatch):
    """Seed-robustness run: every seed is kept and summarised; nothing is selected."""
    from systemic_risk.evaluation.multi_seed import run_multi_seed
    monkeypatch.setattr(cfg.data, "cache_dir", str(tmp_path))
    _small(cfg, panel)
    d = panel.dates
    cfg.eval.crisis_holdout = (str(d[400].date()), str(d[560].date()))
    i = max((k for k, f in enumerate(panel.failure_dates) if f), key=lambda k: panel.failure_dates[k])
    t_fail = panel.date_index(panel.failure_dates[i])
    cs = cfg.case_study
    cs.target_ticker, cs.failure_date = panel.tickers[i], panel.failure_dates[i]
    cs.eval_start, cs.eval_end = str(d[t_fail - 40].date()), str(d[t_fail - 1].date())
    cs.attention_baseline_days = 30
    res = run_multi_seed(panel, cfg, [1, 2], out_dir=str(tmp_path / "ms"), verbose=False)
    assert [r["seed"] for r in res["per_seed"]] == [1, 2]
    s = res["summary"]["pooled_auc_gnn"]
    assert s["min"] <= s["mean"] <= s["max"]
    assert res["summary"]["pooled_auc_camels_logit"]["std"] == 0.0     # baselines do not depend on the seed
    assert (tmp_path / "ms" / "multi_seed_summary.md").exists()
    again = run_multi_seed(panel, cfg, [1, 2], out_dir=str(tmp_path / "ms"), verbose=False)   # resumable
    assert again["per_seed"] == res["per_seed"]
