"""
systemic_risk/features/granger.py
=================================
Granger causality constrains the pipeline in two places.

1. GRAPH EDGES (which bank can transmit risk to which)
   Following Billio, Getmansky, Lo & Pelizzon (2012, Journal of Financial
   Economics, "Econometric measures of connectedness and systemic risk in
   the finance and insurance sectors"), a directed edge i -> j is drawn when
   lagged returns of bank i improve the prediction of bank j's return
   beyond j's own lags. Correlation alone would connect banks that merely
   react to the same macro shock at the same time; Granger causality asks a
   directional, lead-lag question that is closer to "stress at i shows up
   at j later". The GAT only attends over these edges, so attention can
   re-weight plausible transmission channels but cannot invent new ones.

   Safeguards against spurious edges:
   * a FIXED lag order (no searching over lags for the smallest p-value);
   * Benjamini-Hochberg false-discovery-rate control across all N(N-1) pairs;
   * an in-degree cap (most significant parents kept).

   The graph is re-estimated every `edge_recompute_days` from the trailing
   `edge_window_days` only, so the network evolves through time (dynamic
   graph snapshots) and never uses future returns.

2. FEATURE SET (which of the four pillars' variables enter the model)
   A candidate feature is admitted only if it Granger-causes the banks'
   distress proxy (change in equity drawdown) in the TRAINING window,
   tested with the Dumitrescu & Hurlin (2012, Economic Modelling) panel
   Granger non-causality test for heterogeneous panels: a Wald statistic
   W_i is computed per bank, averaged, and standardised to
       Z = sqrt(N / (2K)) * (mean(W_i) - K)  ~  N(0, 1) under H0,
   with K the lag order. Each feature is tested at its native update
   frequency (quarterly call reports and earnings calls are sampled
   quarterly, daily market data daily), otherwise a forward-filled step
   function would be compared against itself thousands of times.

Both tests share one vectorised OLS F-test implementation, validated
against statsmodels' `grangercausalitytests` in tests/test_granger.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from systemic_risk.config import GrangerConfig


# --------------------------------------------------------------------------- #
# Core test
# --------------------------------------------------------------------------- #
def _lag_matrix(series: np.ndarray, lag: int) -> np.ndarray:
    """Columns [s_{t-1}, ..., s_{t-lag}] for t = lag..T-1."""
    t_len = len(series)
    return np.column_stack([series[lag - k: t_len - k] for k in range(1, lag + 1)])


def granger_f_test(y: np.ndarray, x: np.ndarray, lag: int, min_obs: int = 30) -> Tuple[float, float, int]:
    """Does x Granger-cause y?  Returns (F statistic, p-value, n_obs).

    Restricted:    y_t = c + sum_k a_k y_{t-k}                    + e_t
    Unrestricted:  y_t = c + sum_k a_k y_{t-k} + sum_k b_k x_{t-k} + u_t
    F = ((RSS_r - RSS_u) / lag) / (RSS_u / (n - 2*lag - 1)), H0: all b_k = 0.
    This is exactly statsmodels' 'ssr_ftest'. Rows with any NaN are dropped.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) <= lag + 1:
        return np.nan, np.nan, 0
    target = y[lag:]
    ylags = _lag_matrix(y, lag)
    xlags = _lag_matrix(x, lag)
    ok = np.isfinite(target) & np.isfinite(ylags).all(1) & np.isfinite(xlags).all(1)
    n = int(ok.sum())
    df_resid = n - 2 * lag - 1
    if n < min_obs or df_resid <= 0:
        return np.nan, np.nan, n
    target, ylags, xlags = target[ok], ylags[ok], xlags[ok]
    ones = np.ones((n, 1))
    xr = np.hstack([ones, ylags])
    xu = np.hstack([xr, xlags])
    rss_r = _rss(xr, target)
    rss_u = _rss(xu, target)
    if rss_u <= 1e-18:
        return np.nan, np.nan, n
    f = ((rss_r - rss_u) / lag) / (rss_u / df_resid)
    f = max(f, 0.0)
    return float(f), float(stats.f.sf(f, lag, df_resid)), n


def _rss(design: np.ndarray, target: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    return float(resid @ resid)


def benjamini_hochberg(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask of discoveries under BH FDR control (NaNs are never discoveries)."""
    p = np.asarray(pvalues, dtype=float)
    flat = p.ravel()
    valid = np.where(np.isfinite(flat))[0]
    out = np.zeros(flat.shape, dtype=bool)
    if valid.size == 0:
        return out.reshape(p.shape)
    order = valid[np.argsort(flat[valid])]
    m = valid.size
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passed = flat[order] <= thresholds
    if passed.any():
        k = np.max(np.where(passed)[0])
        out[order[: k + 1]] = True
    return out.reshape(p.shape)


# --------------------------------------------------------------------------- #
# 1. Edges
# --------------------------------------------------------------------------- #
@dataclass
class GraphPeriod:
    start: int                 # first panel index this graph applies to (inclusive)
    end: int                   # last index (exclusive)
    adjacency: np.ndarray      # [N, N] bool, adjacency[i, j] = edge i -> j
    pvalues: np.ndarray        # [N, N] Granger p-values used to build it


def pairwise_granger_pvalues(returns: np.ndarray, lag: int, min_obs: int) -> np.ndarray:
    """P[i, j] = p-value of 'returns of i Granger-cause returns of j'."""
    n = returns.shape[0]
    pvals = np.full((n, n), np.nan)
    for j in range(n):
        if np.isfinite(returns[j]).sum() < min_obs:
            continue
        for i in range(n):
            if i == j or np.isfinite(returns[i]).sum() < min_obs:
                continue
            _, p, _ = granger_f_test(returns[j], returns[i], lag, min_obs=min_obs)
            pvals[i, j] = p
    return pvals


def edges_from_pvalues(pvals: np.ndarray, cfg: GrangerConfig) -> np.ndarray:
    if cfg.edge_fdr:
        adj = benjamini_hochberg(pvals, cfg.edge_alpha)
    else:
        adj = np.nan_to_num(pvals, nan=1.0) < cfg.edge_alpha
    np.fill_diagonal(adj, False)
    # In-degree cap: keep each target's most significant parents.
    for j in range(adj.shape[1]):
        parents = np.where(adj[:, j])[0]
        if len(parents) > cfg.max_parents:
            keep = parents[np.argsort(pvals[parents, j])[: cfg.max_parents]]
            adj[:, j] = False
            adj[keep, j] = True
    return adj


def aggregate_returns(returns: np.ndarray, block: int) -> np.ndarray:
    """Sum log returns over non-overlapping blocks of `block` bars, aligned to the LAST column.

    Alignment to the end means the most recent bar always lands in a full
    block (leftover bars at the start are dropped). A block with any missing
    bar is missing, so a bank's first/last partial week is never mixed in.
    """
    if block <= 1:
        return returns
    n, t_len = returns.shape
    k = t_len // block
    if k == 0:
        return np.zeros((n, 0))
    r = returns[:, t_len - k * block:].reshape(n, k, block)
    return r.sum(axis=2)          # NaN propagates: incomplete blocks stay NaN


def dynamic_granger_graphs(returns: np.ndarray, cfg: GrangerConfig, bars_per_day: int = 1,
                           verbose: bool = False) -> List[GraphPeriod]:
    """Sequence of graphs covering the whole panel; graph for [s, s+stride) uses only returns[:, s-window:s].

    With `edge_sampling_days` > 1 the trailing window is first aggregated
    into non-overlapping multi-day returns (e.g. weekly), still using only
    data before `s`.
    """
    n, t_len = returns.shape
    window = cfg.edge_window_days * bars_per_day
    stride = cfg.edge_recompute_days * bars_per_day
    block = max(1, cfg.edge_sampling_days * bars_per_day)
    min_obs = max(30, (window // block) // 4)       # counted in (aggregated) observations
    periods: List[GraphPeriod] = []
    # Before a full trailing window exists, use whatever history there is
    # (at least min_obs); before that the graph is empty (self-loops only).
    start = 0
    while start < t_len:
        end = min(start + stride, t_len)
        hist = aggregate_returns(returns[:, max(0, start - window):start], block)
        if hist.shape[1] >= min_obs:
            pvals = pairwise_granger_pvalues(hist, cfg.edge_lag, min_obs)
            adj = edges_from_pvalues(pvals, cfg)
        else:
            pvals = np.full((n, n), np.nan)
            adj = np.zeros((n, n), dtype=bool)
        periods.append(GraphPeriod(start=start, end=end, adjacency=adj, pvalues=pvals))
        if verbose:
            print(f"    graph [{start:>5},{end:>5}) edges={int(adj.sum())}")
        start = end
    return periods


# --------------------------------------------------------------------------- #
# 2. Features (Dumitrescu-Hurlin panel Granger test)
# --------------------------------------------------------------------------- #
@dataclass
class FeatureTestResult:
    pillar: str
    feature: str
    zbar: float
    pvalue: float
    n_banks: int
    sample_every: int
    kept: bool = False
    reason: str = ""


def native_sampling_interval(x: np.ndarray, cap: int = 63) -> int:
    """Median number of steps between value changes (1 for daily data, ~63 for quarterly)."""
    runs = []
    for row in np.atleast_2d(x):
        v = row[np.isfinite(row)]
        if v.size < 3:
            continue
        change = np.flatnonzero(np.diff(v) != 0)
        if change.size >= 2:
            runs.append(np.median(np.diff(change)))
    if not runs:
        return 1
    return int(np.clip(round(float(np.median(runs))), 1, cap))


def dumitrescu_hurlin(x: np.ndarray, y: np.ndarray, lag: int, sample_every: int, min_obs: int) -> Tuple[float, float, int]:
    """Panel Granger test of x -> y.  x, y: [N, T] (x may be [T] for a system-wide variable)."""
    if x.ndim == 1:
        x = np.broadcast_to(x[None, :], y.shape)
    wald = []
    for i in range(y.shape[0]):
        xs, ys = x[i, ::sample_every], y[i, ::sample_every]
        dy = np.diff(ys)                       # changes in distress (stationary target)
        f, _, n = granger_f_test(dy, xs[1:], lag, min_obs=min_obs)
        if np.isfinite(f):
            wald.append(lag * f)               # Wald = K * F (asymptotically chi2(K))
    n_banks = len(wald)
    if n_banks < 3:
        return np.nan, np.nan, n_banks
    wbar = float(np.mean(wald))
    z = np.sqrt(n_banks / (2.0 * lag)) * (wbar - lag)
    return float(z), float(stats.norm.sf(z)), n_banks


def screen_features(pillars: Dict[str, np.ndarray], feature_names: Dict[str, List[str]],
                    distress_proxy: np.ndarray, train_slice: slice, cfg: GrangerConfig,
                    always_keep: Optional[Dict[str, List[str]]] = None) -> Tuple[Dict[str, List[str]], List[FeatureTestResult]]:
    """Select features per pillar using ONLY `train_slice`. Returns (selected names, full test report)."""
    always_keep = always_keep or {}
    y = distress_proxy[:, train_slice]
    selected: Dict[str, List[str]] = {}
    report: List[FeatureTestResult] = []
    for pillar, arr in pillars.items():
        results = []
        for k, name in enumerate(feature_names[pillar]):
            x = arr[train_slice, k] if arr.ndim == 2 else arr[:, train_slice, k]
            every = native_sampling_interval(x)
            # Quarterly features over a short training window have few points
            # (3 years ~ 12 quarters); require a few residual degrees of freedom
            # beyond the 2*lag+1 regression parameters.
            min_obs = cfg.min_obs_per_bank if every == 1 else 2 * cfg.feature_lag + 4
            z, p, nb = dumitrescu_hurlin(x, y, cfg.feature_lag, every, min_obs)
            results.append(FeatureTestResult(pillar, name, z, p, nb, every))
        sig = [r for r in results if np.isfinite(r.pvalue) and r.pvalue < cfg.feature_alpha]
        for r in sig:
            r.kept, r.reason = True, f"p<{cfg.feature_alpha}"
        if len(sig) < cfg.min_features_per_pillar:
            # Keep the pillar's most significant features so a pillar is never
            # silently dropped; untestable features (too little history in this
            # training window) come last, in their declared order.
            ranked = sorted([r for r in results if not r.kept],
                            key=lambda r: r.pvalue if np.isfinite(r.pvalue) else np.inf)
            for r in ranked[: cfg.min_features_per_pillar - len(sig)]:
                r.kept = True
                r.reason = ("pillar minimum (most significant available)" if np.isfinite(r.pvalue)
                            else "pillar minimum (untestable: insufficient history)")
        for r in results:
            if r.feature in always_keep.get(pillar, []) and not r.kept:
                r.kept, r.reason = True, "always kept"
            if not r.kept:
                r.reason = "not Granger-causal" if np.isfinite(r.pvalue) else "insufficient data"
        selected[pillar] = [r.feature for r in results if r.kept]
        report.extend(results)
    return selected, report
