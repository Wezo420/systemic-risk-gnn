"""Panel assembly, activity mask (survivorship), feature normalisation without leakage."""

import numpy as np

from systemic_risk.data.panel import Panel
from systemic_risk.features.pyramid import build_feature_matrix


def test_panel_shapes_and_failures(panel):
    n, t = panel.n_nodes, panel.n_steps
    assert panel.labels.shape == panel.active.shape == (n, t)
    assert panel.pillars["macro"].shape[0] == t
    assert panel.pillars["capital"].shape[:2] == (n, t)
    failed = [i for i, f in enumerate(panel.failure_dates) if f]
    assert failed, "synthetic panel should contain failures"
    for i in failed:
        f_idx = panel.date_index(panel.failure_dates[i])
        assert not panel.active[i, f_idx:].any()      # removed from the graph at failure
        assert panel.labels[i, f_idx - 5:f_idx].all()
    # Labels never count where the bank is inactive.
    assert not (panel.label_mask & ~panel.active).any()


def test_panel_save_load_roundtrip(panel, tmp_path):
    path = tmp_path / "p.npz"
    panel.save(str(path))
    q = Panel.load(str(path))
    assert q.tickers == panel.tickers
    np.testing.assert_array_equal(q.labels, panel.labels)
    np.testing.assert_allclose(q.pillars["capital"], panel.pillars["capital"], equal_nan=True)
    assert len(q.events) == len(panel.events)


def test_feature_matrix_uses_training_statistics_only(panel):
    sel = {k: v[:3] for k, v in panel.feature_names.items()}
    fm = build_feature_matrix(panel, sel, slice(0, 400))
    assert fm.x.dtype == np.float32 and np.isfinite(fm.x).all()
    assert "capital:missing" in fm.names and "sentiment:missing" in fm.names
    assert (fm.x[~panel.active] == 0).all()           # inactive nodes carry no signal

    # Perturbing the future must not change how the past is normalised.
    pert = Panel(**{**panel.__dict__, "pillars": {k: v.copy() for k, v in panel.pillars.items()}})
    pert.pillars["market"][:, 500:] *= 100
    fm2 = build_feature_matrix(pert, sel, slice(0, 400))
    np.testing.assert_array_equal(fm.x[:, :400], fm2.x[:, :400])
    np.testing.assert_array_equal(fm.mean, fm2.mean)
