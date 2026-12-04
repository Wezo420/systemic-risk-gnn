"""
systemic_risk/data/labels.py
============================
Distress labels and distress events.

Label definition (forward-looking, horizon H trading days)
----------------------------------------------------------
    y[i, t] = 1  iff  within (t, t+H] bank i is closed by the FDIC,
                 OR   bank i's equity suffers a peak-to-trough drawdown of at
                      least `crash` inside the window [t, t+H]:
                          max_{t <= u <= s <= t+H} (1 - P_s / P_u) >= crash.

Failures are the strictest, regulatory notion of distress but are rare
among listed banks. Severe equity crashes (>= 40% within two trading
weeks) are the market-based notion of a crisis event widely used in the
early-warning literature, e.g. the "bank equity crash" definition of
Baron, Verner & Xiong (2021, Quarterly Journal of Economics), here applied
at the bank level and a much shorter horizon. Together they give enough
positive examples to train and evaluate on, while each positive is still
an economically severe event.

`label_mask` marks bank-days whose label is actually known: the bank is
active, and either the full horizon has been observed or a failure occurs
within it. The final H days of a delisted-but-not-failed bank (e.g.
acquired) are therefore excluded rather than silently labelled 0.

Events (for lead-time analysis)
-------------------------------
An event is the bank-day on which distress materialises: the failure
date, or the first day s on which the drawdown from the running peak of
the previous H days reaches `crash`. Events of the same bank within
`merge_days` of an earlier event are merged into that earlier event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class DistressEvent:
    node: int
    t: int            # index into the panel's date axis
    kind: str         # "failure" | "crash"


def failure_index(dates, failure_date: Optional[str]) -> Optional[int]:
    """Index of the first panel date on/after the FDIC closing date (None if outside the panel)."""
    if failure_date is None:
        return None
    import pandas as pd

    idx = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(failure_date))))
    return idx if idx < len(dates) else None


def forward_max_drawdown(prices: np.ndarray, horizon: int) -> np.ndarray:
    """dd[t] = max over t<=u<=s<=t+horizon of 1 - P_s/P_u (NaN where the window is incomplete).

    O(T * horizon): for each start t we sweep k = 0..horizon keeping the
    running peak, which is exact and fast for horizons of a few days.
    """
    t_len = len(prices)
    dd = np.full(t_len, np.nan)
    if t_len == 0:
        return dd
    valid_end = t_len - horizon                         # windows [t, t+h] fully inside the series
    if valid_end <= 0:
        return dd
    peak = prices[:valid_end].copy()
    worst = np.zeros(valid_end)
    for k in range(1, horizon + 1):
        cur = prices[k:k + valid_end]
        peak = np.fmax(peak, cur)
        worst = np.fmax(worst, 1.0 - cur / peak)
    worst[np.isnan(prices[:valid_end])] = np.nan
    dd[:valid_end] = worst
    return dd


def trailing_drawdown(prices: np.ndarray, window: int) -> np.ndarray:
    """1 - P_t / max(P_{t-window..t}); used for crash-event dating and as the Granger distress proxy."""
    import pandas as pd

    s = pd.Series(prices)
    peak = s.rolling(window + 1, min_periods=1).max()
    return (1.0 - s / peak).to_numpy()


def build_labels(prices: np.ndarray, active: np.ndarray, dates, failure_dates: List[Optional[str]],
                 horizon: int, crash: float, merge_days: int):
    """Returns labels [N,T] int8, label_mask [N,T] bool, events list.

    prices  : [N, T] adjusted close (NaN where not trading)
    active  : [N, T] bool, bank is a live node of the graph on that day
    """
    n, t_len = prices.shape
    labels = np.zeros((n, t_len), dtype=np.int8)
    mask = np.zeros((n, t_len), dtype=bool)
    events: List[DistressEvent] = []

    for i in range(n):
        p = prices[i]
        fwd_dd = forward_max_drawdown(p, horizon)
        crash_pos = np.nan_to_num(fwd_dd, nan=0.0) >= crash
        known = ~np.isnan(fwd_dd)

        f_idx = failure_index(dates, failure_dates[i])
        fail_pos = np.zeros(t_len, dtype=bool)
        if f_idx is not None:
            fail_pos[max(0, f_idx - horizon):f_idx] = True   # failure within (t, t+H]

        labels[i] = (crash_pos | fail_pos).astype(np.int8)
        mask[i] = active[i] & (known | fail_pos)

        # ---- events ------------------------------------------------------
        cand = []
        if f_idx is not None:
            cand.append((f_idx, "failure"))
        trail = trailing_drawdown(p, horizon)
        crash_days = np.where((np.nan_to_num(trail, nan=0.0) >= crash) & active[i])[0]
        cand.extend((int(s), "crash") for s in crash_days)
        cand.sort()
        last = -10**9
        for t_ev, kind in cand:
            if t_ev - last > merge_days:
                events.append(DistressEvent(node=i, t=t_ev, kind=kind))
                last = t_ev
            elif kind == "failure":
                # A failure shortly after a crash is the same episode; keep the
                # earlier crash date but record that it ended in failure.
                events[-1].kind = "crash+failure"
    return labels, mask, events
