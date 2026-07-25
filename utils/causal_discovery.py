"""
utils/causal_discovery.py
==========================
Builds the directed "causal skeleton" over institutions that the GAT
operates on, using pairwise Granger causality tests instead of a naive
correlation matrix.

Why Granger causality instead of correlation
----------------------------------------------
Two banks' CDS spreads can be highly correlated simply because both
react to the SAME macro shock (VIX spike) at the same time -- that is
NOT contagion, it is common exposure, and building a graph edge from
correlation alone would have the GAT "discover" a transmission channel
that doesn't exist. Granger causality instead asks a directional,
falsifiable question: "do LAGGED values of bank i's risk indicator
improve the prediction of bank j's CURRENT risk indicator, beyond what
j's own history already tells us?" A significant answer is evidence of
an actual lead-lag transmission channel (e.g. a funding-market
freeze at bank i showing up in bank j's CDS spread two days later),
which is a much better prior for where financial contagion can
actually flow.

The resulting adjacency matrix becomes the (static-per-window) edge
set fed into PyTorch Geometric; the GAT then learns to weight those
candidate edges dynamically per timestep via attention, but it never
has to consider edges Granger causality has already ruled out as
spurious -- this is the "Causal Edge Discovery -> constrains -> Spatial
Attention" pipeline described in the project architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

from config import CausalConfig


@dataclass
class CausalEdge:
    source: int          # index of the "causing" node (i -> j)
    target: int          # index of the "caused" node
    best_lag: int          # lag (in days) at which the causal signal is strongest
    p_value: float          # minimum p-value across tested lags at best_lag
    stability: float        # fraction of rolling windows in which this edge was significant


@dataclass
class DynamicPeriod:
    """One period's causal graph in dynamic (per-window) discovery mode."""
    period_start: int           # absolute day index, inclusive
    period_end: int             # absolute day index, exclusive
    adjacency: np.ndarray        # [N, N] binary adjacency for this period
    edges: List[CausalEdge]       # diagnostic detail for this period's edges


class GrangerCausalityDiscovery:
    """
    Runs rolling-window, pairwise Granger causality tests over a chosen
    scalar risk indicator per node (by default: CDS spread, since it is
    the most liquid, fastest-updating market-implied risk signal) and
    assembles a directed adjacency matrix that is stable across time,
    not just significant in a single lucky window.
    """

    def __init__(self, cfg: CausalConfig):
        self.cfg = cfg

    def discover(
        self, series: np.ndarray, window: int, stride: int = 20
    ) -> Tuple[np.ndarray, List[CausalEdge]]:
        """
        Parameters
        ----------
        series : np.ndarray, shape [N, T]
            One scalar time series per node (e.g. CDS spread) used as
            the causal-discovery signal. Using a single, liquid,
            high-signal-to-noise series (rather than the full feature
            vector) keeps the O(N^2) pairwise testing tractable and
            avoids overfitting spurious lag relationships to noisy
            slow-moving ratios.
        window : int
            Rolling window length (in days) for each Granger test.
        stride : int
            Step size between rolling windows -- larger stride trades
            off temporal resolution of the causal graph for speed.

        Returns
        -------
        adjacency : np.ndarray [N, N], binary, adjacency[i, j] = 1 means
            "i Granger-causes j" (edge direction i -> j), pruned to the
            top `max_causal_parents` in-edges per node.
        edges : list of CausalEdge with full diagnostic detail, useful
            for logging / the XAI module ("Bank X's risk is Granger-
            caused by Bank Y with a 2-day lag, p=0.01").
        """
        n, t = series.shape
        significant_counts = np.zeros((n, n), dtype=int)
        total_windows = 0
        best_lag_map: Dict[Tuple[int, int], int] = {}
        best_pval_map: Dict[Tuple[int, int], float] = {}

        starts = list(range(0, t - window + 1, stride))
        for start in starts:
            total_windows += 1
            end = start + window
            chunk = series[:, start:end]
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    is_sig, lag, pval = self._pairwise_test(chunk[i], chunk[j])
                    if is_sig:
                        significant_counts[i, j] += 1
                        key = (i, j)
                        if key not in best_pval_map or pval < best_pval_map[key]:
                            best_pval_map[key] = pval
                            best_lag_map[key] = lag

        stability = significant_counts / max(total_windows, 1)
        adjacency = (stability >= self.cfg.min_stable_fraction).astype(int)
        adjacency = self._prune_to_top_parents(adjacency, stability)

        edges = [
            CausalEdge(
                source=i, target=j,
                best_lag=best_lag_map.get((i, j), -1),
                p_value=best_pval_map.get((i, j), 1.0),
                stability=float(stability[i, j]),
            )
            for i in range(n) for j in range(n)
            if adjacency[i, j] == 1
        ]
        return adjacency, edges

    def discover_dynamic(
        self, series: np.ndarray, window: int, recompute_stride_days: int
    ) -> List["DynamicPeriod"]:
        """
        Produces a SEQUENCE of causal graphs instead of one static graph
        for the whole series -- this is what makes the graph the GAT
        operates on genuinely dynamic across time, not just the
        attention weights layered on top of a fixed skeleton.

        Each period [period_start, period_end) is assigned the graph
        discovered from the `window` days immediately BEFORE
        period_start (a trailing/backward-looking lookback). This is
        deliberately causal in the plain-English sense too: the graph
        used to score day T never depends on anything after T, so this
        is safe to use unchanged at evaluation/deployment time, not just
        during training -- a real deployed system would recompute its
        causal skeleton on a rolling basis exactly this way.

        Parameters
        ----------
        series : np.ndarray, shape [N, T]
            Same scalar per-node signal as `discover()` (CDS spread by
            convention).
        window : int
            Trailing lookback (days) used for each period's graph,
            passed through to `discover()`.
        recompute_stride_days : int
            How many days each graph stays in effect before the next
            recomputation.

        Returns
        -------
        List[DynamicPeriod], each holding the [period_start, period_end)
        day range and that period's (adjacency, edges).
        """
        n, t = series.shape
        periods: List[DynamicPeriod] = []
        period_start = window  # need at least one full lookback before the first graph
        while period_start < t:
            period_end = min(period_start + recompute_stride_days, t)
            lookback = series[:, max(0, period_start - window):period_start]
            sub_stride = max(lookback.shape[1] // 3, 10)
            adjacency, edges = self.discover(lookback, window=lookback.shape[1], stride=sub_stride)
            periods.append(DynamicPeriod(
                period_start=period_start, period_end=period_end,
                adjacency=adjacency, edges=edges,
            ))
            period_start = period_end
        return periods

    # ------------------------------------------------------------------ #
    def _pairwise_test(self, x_causing: np.ndarray, y_caused: np.ndarray) -> Tuple[bool, int, float]:
        """
        Runs `statsmodels.tsa.stattools.grangercausalitytests` for
        lags 1..max_lag on the bivariate series [y_caused, x_causing]
        (statsmodels convention: first column is the "effect" series),
        and returns whether ANY tested lag is significant at
        `significance_level`, plus the strongest (lowest-p-value) lag.

        We use the SSR-based F-test ('ssr_ftest'), the standard choice
        for linear Granger causality, since it's robust and
        well-understood for the moderate sample sizes typical of a
        rolling window of daily financial data (60-250 observations).
        """
        data = np.column_stack([y_caused, x_causing])
        # De-mean + tiny noise floor to avoid perfectly collinear/constant
        # series raising a LinAlgError during OLS fitting.
        data = data - data.mean(axis=0)
        data += np.random.default_rng(0).normal(0, 1e-8, data.shape)

        try:
            result = grangercausalitytests(data, maxlag=self.cfg.max_lag, verbose=False)
        except Exception:
            return False, -1, 1.0

        best_lag, best_p = -1, 1.0
        for lag, res in result.items():
            p = res[0]["ssr_ftest"][1]
            if p < best_p:
                best_p, best_lag = p, lag

        return best_p < self.cfg.significance_level, best_lag, best_p

    def _prune_to_top_parents(self, adjacency: np.ndarray, stability: np.ndarray) -> np.ndarray:
        """
        Caps in-degree at `max_causal_parents` per node, keeping only
        the most stable (highest-stability-fraction) causal parents.
        This bounds the GAT's per-node neighborhood size, which keeps
        attention weights interpretable (a node with 200 "causal
        parents" produces diffuse, hard-to-explain attention) and keeps
        training compute predictable.
        """
        n = adjacency.shape[0]
        pruned = np.zeros_like(adjacency)
        for j in range(n):
            parents = np.where(adjacency[:, j] == 1)[0]
            if len(parents) <= self.cfg.max_causal_parents:
                pruned[parents, j] = 1
                continue
            ranked = sorted(parents, key=lambda i: -stability[i, j])
            top = ranked[: self.cfg.max_causal_parents]
            pruned[top, j] = 1
        return pruned


def adjacency_to_edge_index(adjacency: np.ndarray) -> np.ndarray:
    """
    Converts an [N, N] binary adjacency matrix into PyTorch Geometric's
    `edge_index` format: a [2, num_edges] array where edge_index[0, k]
    is the source node and edge_index[1, k] is the target node of edge k.
    """
    src, dst = np.nonzero(adjacency)
    return np.stack([src, dst], axis=0)


if __name__ == "__main__":
    # Smoke test with a small synthetic lead-lag system: node 0 leads
    # node 1 by 2 days; node 2 is independent noise.
    rng = np.random.default_rng(0)
    t = 300
    base = rng.normal(0, 1, t).cumsum()
    node0 = base + rng.normal(0, 0.1, t)
    node1 = np.roll(base, 2) + rng.normal(0, 0.1, t)
    node2 = rng.normal(0, 1, t).cumsum()
    series = np.stack([node0, node1, node2])

    from config import CONFIG

    discovery = GrangerCausalityDiscovery(CONFIG.causal)
    adj, edges = discovery.discover(series, window=120, stride=40)
    print("Adjacency:\n", adj)
    for e in edges:
        print(e)
