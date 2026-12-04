"""Dynamic snapshots, disjoint-union batching, GAT+GRU forward pass, MC Dropout."""

import numpy as np
import torch

from systemic_risk.config import ModelConfig
from systemic_risk.features.granger import GraphPeriod
from systemic_risk.graph.snapshots import SnapshotGraphs, make_batch, window_ends
from systemic_risk.models.gat_gru import MCDropoutPredictor, SpatioTemporalGNN


def _graphs(n=4, t=30):
    a1 = np.zeros((n, n), bool); a1[0, 1] = a1[2, 3] = True
    a2 = np.zeros((n, n), bool); a2[1, 0] = True
    active = np.ones((n, t), bool)
    active[3, 20:] = False                               # bank 3 fails at t=20
    return SnapshotGraphs([GraphPeriod(0, 15, a1, None), GraphPeriod(15, t, a2, None)], active), active


def test_snapshots_are_dynamic_and_respect_activity():
    g, _ = _graphs()
    assert {tuple(e) for e in g.edges_at(5).T} == {(0, 1), (2, 3)}
    assert {tuple(e) for e in g.edges_at(16).T} == {(1, 0)}
    a1 = np.zeros((4, 4), bool); a1[2, 3] = True
    g2 = SnapshotGraphs([GraphPeriod(0, 30, a1, None)], g.active)
    assert g2.n_edges_at(19) == 1 and g2.n_edges_at(20) == 0   # edges to a failed bank disappear


def test_make_batch_offsets():
    g, active = _graphs()
    x = np.random.randn(4, 30, 3).astype(np.float32)
    labels = np.zeros((4, 30), np.int8); mask = active.copy()
    b = make_batch(x, labels, mask, g, [14, 16], seq_len=3)
    assert b.x.shape == (2, 3, 4, 3)
    # window 1 (b=1), snapshot l=2 is t=16 -> offset (1*3+2)*4 = 20, edge 1->0
    lo, hi = b.last_edge_slice[1]
    assert b.edge_index[:, lo:hi].tolist() == [[21], [20]]
    np.testing.assert_array_equal(b.x[0, -1].numpy(), x[:, 14])
    assert window_ends(0, 10, 3) == list(range(2, 10))


def _model(f=5, dropout=0.3):
    return SpatioTemporalGNN(ModelConfig(in_channels=f, gat_hidden=8, gat_heads=2, gru_hidden=8, mlp_hidden=8,
                                         dropout=dropout, mc_passes=20))


def test_forward_shapes_and_attention():
    g, active = _graphs()
    x = np.random.randn(4, 30, 5).astype(np.float32)
    b = make_batch(x, np.zeros((4, 30), np.int8), active, g, [10, 25], seq_len=4)
    m = _model().eval()
    logits, att = m(b.x, b.edge_index, return_attention=True)
    assert logits.shape == (2, 4) and torch.isfinite(logits).all()
    ei, alpha = att[0]
    assert ei.min() >= 0 and ei.max() < 4
    for node in range(4):                               # softmax over incoming edges (incl. self-loop)
        assert torch.allclose(alpha[ei[1] == node].sum(0), torch.ones(alpha.shape[1]), atol=1e-5)


def test_self_features_reach_output_without_edges():
    m = _model(dropout=0.0).eval()
    x = torch.zeros(1, 3, 2, 5)
    x2 = x.clone(); x2[0, :, 1] = 3.0
    empty = torch.zeros((2, 0), dtype=torch.long)
    out1, _ = m(x, empty); out2, _ = m(x2, empty)
    assert out1[0, 0] == out2[0, 0] and out1[0, 1] != out2[0, 1]   # no edges -> no cross-bank leakage


def test_mc_dropout_produces_distribution_and_restores_mode():
    g, active = _graphs()
    x = np.random.randn(4, 30, 5).astype(np.float32)
    b = make_batch(x, np.zeros((4, 30), np.int8), active, g, [12], seq_len=4)
    m = _model().eval()
    pred = MCDropoutPredictor(m, passes=30).predict(b.x, b.edge_index)
    assert pred["samples"].shape == (30, 1, 4)
    assert (pred["std"] > 0).all()
    assert (pred["lower"] <= pred["mean"]).all() and (pred["mean"] <= pred["upper"]).all()
    assert not m.training                               # mode restored after sampling
    with torch.no_grad():
        a, _ = m(b.x, b.edge_index); c, _ = m(b.x, b.edge_index)
    assert torch.equal(a, c)                            # eval mode is deterministic
