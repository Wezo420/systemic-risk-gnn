"""
systemic_risk/features/pyramid.py
=================================
Builds the per-node, per-day feature tensor from the four pillars.

    capital (quarterly) | market (daily) | macro (daily/weekly/quarterly) | sentiment (quarterly)

The pillars move at very different speeds. Stacking them per day lets
the GAT+GRU learn interactions a single-pillar model cannot, e.g. a
slow structural weakness (large unrealised securities losses, an
uninsured deposit base) that only becomes dangerous when a fast market
signal (a volatility spike) or a tone shift on the earnings call arrives.

Only features admitted by the Granger screen (features/granger.py) are
used. Normalisation statistics come from the TRAINING slice and active
bank-days only, and are then frozen, so validation and test data never
influence the scaling. Missing values (a bank without transcript
coverage, an early quarter without a published call report) become 0
(the training mean) AND raise a per-pillar missing indicator, so the
model can tell "average" apart from "unknown".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from systemic_risk.data.panel import Panel

# Pillars whose availability varies by bank (they get a missing indicator).
_MISSING_INDICATOR_PILLARS = ("capital", "sentiment")
CLIP_Z = 5.0   # winsorise standardised values; protects the GAT from single extreme prints


@dataclass
class FeatureMatrix:
    x: np.ndarray                 # [N, T, F] float32, normalised, no NaNs
    names: List[str]              # column names, "pillar:feature"
    pillar_of: List[str]          # pillar of each column
    mean: np.ndarray              # normalisation statistics (fit on training data only)
    std: np.ndarray


def gather_raw(panel: Panel, selected: Dict[str, List[str]]):
    """Stack the selected raw columns (macro broadcast to all nodes). Returns (raw [N,T,F], names, pillars)."""
    n, t = panel.n_nodes, panel.n_steps
    blocks, names, pillars = [], [], []
    for pillar in ("capital", "market", "macro", "sentiment"):
        cols = selected.get(pillar, [])
        if not cols:
            continue
        arr = panel.pillars[pillar]
        idx = [panel.feature_names[pillar].index(c) for c in cols]
        block = arr[:, idx] if arr.ndim == 2 else arr[:, :, idx]
        if block.ndim == 2:  # system-wide macro block [T, F] -> [N, T, F]
            block = np.broadcast_to(block[None], (n, t, block.shape[-1]))
        blocks.append(np.asarray(block, dtype=np.float64))
        names += [f"{pillar}:{c}" for c in cols]
        pillars += [pillar] * len(cols)
    return np.concatenate(blocks, axis=-1), names, pillars


def build_feature_matrix(panel: Panel, selected: Dict[str, List[str]], train_slice: slice,
                         stats: Optional[tuple] = None) -> FeatureMatrix:
    """Normalise with training-only statistics (or the provided ones) and add missing indicators."""
    raw, names, pillars = gather_raw(panel, selected)
    if stats is None:
        train = raw[:, train_slice][panel.active[:, train_slice]]          # active bank-days only
        mean = np.nanmean(train, axis=0)
        std = np.nanstd(train, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    else:
        mean, std = stats
    z = np.clip((raw - mean) / std, -CLIP_Z, CLIP_Z)

    indicators, ind_names = [], []
    for pillar in _MISSING_INDICATOR_PILLARS:
        cols = [k for k, p in enumerate(pillars) if p == pillar]
        if cols:
            indicators.append(np.isnan(z[:, :, cols]).mean(axis=-1, keepdims=True) > 0.5)
            ind_names.append(f"{pillar}:missing")
    z = np.nan_to_num(z, nan=0.0)
    if indicators:
        z = np.concatenate([z] + [i.astype(np.float64) for i in indicators], axis=-1)
        names = names + ind_names
        pillars = pillars + [n.split(":")[0] for n in ind_names]
    z[~panel.active] = 0.0                     # inactive nodes carry no information
    return FeatureMatrix(x=z.astype(np.float32), names=names, pillar_of=pillars, mean=mean, std=std)
