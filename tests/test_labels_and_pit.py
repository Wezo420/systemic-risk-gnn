"""Labels and point-in-time (no look-ahead) alignment of every pillar."""

import numpy as np
import pandas as pd

from systemic_risk.data.labels import build_labels, forward_max_drawdown, trailing_drawdown
from systemic_risk.data.sentiment import SENTIMENT_FEATURES, align_sentiment
from systemic_risk.data.sources.fdic import CAPITAL_FEATURES, align_point_in_time
from systemic_risk.data.sources.macro import _lag_and_align


def test_forward_max_drawdown():
    p = np.array([100, 110, 99, 55, 60, 120, 120.0])
    dd = forward_max_drawdown(p, horizon=3)
    assert dd[0] == np.float64(1 - 55 / 110)          # peak 110 then trough 55 within 3 steps
    assert dd[3] == 0.0                               # only rises afterwards
    assert np.isnan(dd[-1])                           # incomplete window -> unknown


def test_trailing_drawdown():
    p = np.array([10, 12, 6, 9.0])
    assert trailing_drawdown(p, 3)[2] == 0.5


def test_labels_crash_failure_and_mask():
    dates = pd.bdate_range("2020-01-01", periods=60)
    p = np.full((2, 60), 100.0)
    p[0, 30:] = 50.0                                 # 50% crash on day 30
    p[1, 45:] = np.nan                               # bank 1 fails on day 45
    active = ~np.isnan(p)
    labels, mask, events = build_labels(p, active, dates, [None, str(dates[45].date())],
                                        horizon=10, crash=0.4, merge_days=60)
    assert labels[0, 20:30].all() and not labels[0, :19].any() and not labels[0, 31:].any()
    assert labels[1, 35:45].all() and not labels[1, :35].any()
    assert mask[1, 35:45].all()                      # failure labels known though prices stop
    assert not mask[1, 45:].any()                    # failed bank is no longer scored
    kinds = sorted(e.kind for e in events)
    assert kinds == ["crash", "failure"]


def test_call_reports_only_after_publication_lag():
    q = pd.DataFrame(np.arange(2 * len(CAPITAL_FEATURES), dtype=float).reshape(2, -1), columns=CAPITAL_FEATURES,
                     index=pd.DatetimeIndex(["2020-03-31", "2020-06-30"]))
    dates = pd.date_range("2020-04-01", "2020-09-30")
    out = align_point_in_time(q, dates, lag_days=45)
    assert out.loc[:"2020-05-14"].isna().all().all()            # Q1 report not yet published
    assert out.loc["2020-05-15", CAPITAL_FEATURES[0]] == 0.0    # published 45 days after quarter end
    assert out.loc["2020-08-13", CAPITAL_FEATURES[0]] == 0.0
    assert out.loc["2020-08-14", CAPITAL_FEATURES[0]] == q.iloc[1, 0]


def test_macro_release_lag():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.DatetimeIndex(["2021-01-01", "2021-01-08", "2021-01-15"]))
    dates = pd.date_range("2021-01-01", "2021-01-20")
    a = _lag_and_align(s, dates, lag_days=7)
    assert np.isnan(a[0]) and a[7] == 1.0 and a[14] == 2.0 and a[13] == 1.0


def test_sentiment_available_day_after_call_and_goes_stale():
    scores = pd.DataFrame({"symbol": ["X", "X"], "call_date": pd.to_datetime(["2022-01-20", "2022-04-20"]),
                           **{f: [0.1, 0.2] for f in SENTIMENT_FEATURES}})
    dates = pd.date_range("2022-01-19", "2023-03-01")
    a = align_sentiment(scores, "X", dates, lag_days=1, max_staleness_days=200)
    d = {str(x.date()): i for i, x in enumerate(dates)}
    assert np.isnan(a[d["2022-01-20"]]).all()          # not usable on the call day itself
    assert a[d["2022-01-21"], 0] == 0.1
    assert a[d["2022-04-21"], 0] == 0.2
    assert np.isnan(a[d["2023-02-01"]]).all()          # > 200 days old -> treated as missing
    assert np.isnan(align_sentiment(scores, None, dates, 1)).all()
