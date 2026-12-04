"""
systemic_risk/models/camels.py
==============================
Baselines the GNN is compared against.

1. CamelsCompositeTrigger -- the "traditional CAMELS-based regulatory trigger"
   US supervisors rate banks on Capital, Asset quality, Management,
   Earnings, Liquidity and Sensitivity to market risk (CAMELS). Between
   on-site exams, off-site surveillance screens call-report ratios for
   deterioration. This baseline reproduces that logic transparently: each
   CAMELS ratio (systemic_risk/data/sources/fdic.py) is standardised
   against the TRAINING-period cross-section, signed so that higher
   means riskier, averaged within its component, and the six components
   are averaged into one composite score. An alarm fires when the score
   exceeds a threshold calibrated on validation data.

2. CamelsLogit -- a stronger statistical CAMELS model
   A logistic regression on the same call-report ratios, in the spirit of
   the Federal Reserve's SEER model and the FDIC's SCOR off-site rating
   systems (Cole, Cornyn & Gunther, 1995, Federal Reserve Bulletin;
   Collier, Forbush, Nuxoll & O'Keefe, 2003, FDIC Banking Review).
   Using a fitted model rather than only the equal-weight composite makes
   the comparison conservative: any advantage the GNN shows is over the
   best version of a CAMELS-only trigger, not over a straw man.

3. FeatureLogit -- a non-graph, non-temporal benchmark on ALL selected
   features. It isolates what the graph + recurrent architecture adds
   beyond simply having the same four pillars of data.

All baselines see exactly the same point-in-time data as the GNN
(call reports only after their publication lag) and are fit on the same
training slice of each walk-forward fold.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from systemic_risk.data.panel import Panel
from systemic_risk.data.sources.fdic import CAMELS_COMPONENTS


def _train_rows(active: np.ndarray, label_mask: np.ndarray, train_slice: slice):
    rows = np.zeros_like(active)
    rows[:, train_slice] = True
    return rows & active & label_mask


@dataclass
class CamelsCompositeTrigger:
    components: Dict[str, List[tuple]] = field(default_factory=lambda: CAMELS_COMPONENTS)
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def fit(self, panel: Panel, train_slice: slice) -> "CamelsCompositeTrigger":
        cap = panel.pillars["capital"]
        train = cap[:, train_slice][panel.active[:, train_slice]]
        self.mean_ = np.nanmean(train, axis=0)
        self.std_ = np.nanstd(train, axis=0)
        self.std_[~np.isfinite(self.std_) | (self.std_ < 1e-8)] = 1.0
        self.mean_ = np.nan_to_num(self.mean_)
        return self

    def score(self, panel: Panel) -> np.ndarray:
        """[N, T] composite CAMELS distress score (higher = riskier); NaN where no call report yet."""
        cap = panel.pillars["capital"]
        names = panel.feature_names["capital"]
        z = np.clip((cap - self.mean_) / self.std_, -5, 5)
        comps = []
        # nanmean over all-NaN slices (bank-days before the first call report)
        # correctly yields NaN; silence numpy's "Mean of empty slice" warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for items in self.components.values():
                cols = [sign * z[:, :, names.index(feat)] for feat, sign in items if feat in names]
                if cols:
                    comps.append(np.nanmean(np.stack(cols), axis=0))
            return np.nanmean(np.stack(comps), axis=0)


class _LogitBaseline:
    """Shared fit/score logic for logistic-regression baselines over [N, T, F] inputs."""

    def __init__(self, c: float = 0.1):
        # class_weight="balanced": distress is rare; without reweighting the
        # logit would learn to predict "no distress" almost everywhere.
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000))
        self.fill_: Optional[np.ndarray] = None
        self.degenerate_ = False

    def _inputs(self, panel: Panel) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, panel: Panel, train_slice: slice):
        x = self._inputs(panel)
        rows = _train_rows(panel.active, panel.label_mask, train_slice)
        xt = x[rows]
        self.fill_ = np.nan_to_num(np.nanmean(xt, axis=0))
        xt = np.where(np.isnan(xt), self.fill_, xt)
        y = panel.labels[rows]
        # With no distress example in the training window a logit cannot be
        # fit; the baseline then scores every bank-day identically (it has
        # learnt nothing), which is reported as AUC 0.5 rather than crashing.
        self.degenerate_ = len(np.unique(y)) < 2
        if not self.degenerate_:
            self.model.fit(xt, y)
        return self

    def score(self, panel: Panel) -> np.ndarray:
        x = self._inputs(panel)
        n, t, f = x.shape
        if self.degenerate_:
            return np.zeros((n, t))
        flat = x.reshape(-1, f)
        flat = np.where(np.isnan(flat), self.fill_, flat)
        return self.model.predict_proba(flat)[:, 1].reshape(n, t)


class CamelsLogit(_LogitBaseline):
    """SEER/SCOR-style logit on the CAMELS call-report ratios only."""

    def _inputs(self, panel: Panel) -> np.ndarray:
        return panel.pillars["capital"]


class FeatureLogit(_LogitBaseline):
    """Logit on a precomputed [N, T, F] feature matrix (no graph, no temporal memory)."""

    def __init__(self, x: np.ndarray, c: float = 0.1):
        super().__init__(c)
        self.x = x

    def _inputs(self, panel: Panel) -> np.ndarray:
        return self.x
