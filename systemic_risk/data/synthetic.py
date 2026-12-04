"""
systemic_risk/data/synthetic.py
===============================
A small synthetic bank panel in exactly the real `Panel` format.

Purpose: offline unit/integration tests, CI, and a no-API-key demo of
the whole pipeline. It is NOT data, and no metric computed on it should
be cited as a real-world result.

The generator encodes the mechanisms the model is meant to detect, so
tests can check that each component actually works:
  * a latent systemic stress factor (mean-reverting with jumps);
  * contagion channels: some "hub" banks' returns lead other banks' returns
    by one day, which Granger causality should recover as edges;
  * bank fragility that slowly erodes quarterly capital ratios and
    earnings-call tone before price crashes;
  * a couple of banks that fail, so failure labels and node removal are exercised.
The real `assemble_panel` is used for features, labels and masks, so
synthetic and real panels go through the same code path.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from systemic_risk.config import Config, get_config
from systemic_risk.data.panel import Panel, assemble_panel
from systemic_risk.data.sentiment import SENTIMENT_FEATURES
from systemic_risk.data.sources.fdic import CAPITAL_FEATURES
from systemic_risk.data.sources.macro import MACRO_FEATURES
from systemic_risk.data.universe import BankSpec


def make_synthetic_panel(n_banks: int = 12, n_days: int = 1500, seed: int = 0, cfg: Optional[Config] = None,
                         n_failures: int = 2) -> Panel:
    rng = np.random.default_rng(seed)
    cfg = cfg or get_config()
    dates = pd.bdate_range("2010-01-04", periods=n_days)

    # --- latent systemic stress (OU + jumps) --------------------------------
    stress = np.zeros(n_days)
    for t in range(1, n_days):
        jump = rng.uniform(1.0, 2.5) if rng.random() < 0.006 else 0.0
        stress[t] = stress[t - 1] - 0.04 * stress[t - 1] + rng.normal(0, 0.08) + jump
    stress = np.clip(stress, 0, None)

    # --- bank fragility and returns with lead-lag contagion -------------------
    fragility = rng.uniform(0.5, 1.5, n_banks)
    idio = np.zeros((n_banks, n_days))
    for t in range(1, n_days):
        idio[:, t] = 0.98 * idio[:, t - 1] + rng.normal(0, 0.05, n_banks)
    risk = fragility[:, None] * stress[None, :] + np.clip(idio, 0, None)
    hubs = np.arange(min(3, n_banks))
    ret = rng.normal(0.0003, 0.012, (n_banks, n_days)) - 0.012 * risk * rng.random((n_banks, n_days))
    for j in range(len(hubs), n_banks):                 # each non-hub follows one hub with a 1-day lag
        h = hubs[j % len(hubs)]
        ret[j, 1:] += 0.6 * ret[h, :-1]
    # Occasional sharp crash episodes for the most fragile banks during stress.
    for i in range(n_banks):
        for t in np.where((risk[i] > np.quantile(risk[i], 0.995)))[0][:3]:
            ret[i, t:t + 5] -= rng.uniform(0.08, 0.15)
    price = 50 * np.exp(np.cumsum(ret, axis=1))

    failing = rng.choice(np.arange(len(hubs), n_banks), size=min(n_failures, n_banks - len(hubs)), replace=False)
    failure_dates = {}
    for k, i in enumerate(failing):
        t_fail = int(n_days * (0.55 + 0.3 * k / max(1, len(failing))))
        price[i, t_fail - 15:t_fail] *= np.linspace(1.0, 0.25, 15)     # collapse into failure
        failure_dates[i] = str(dates[t_fail].date())

    frames = {}
    for i in range(n_banks):
        last = n_days if i not in failure_dates else dates.get_loc(pd.Timestamp(failure_dates[i]))
        p = price[i, :last]
        frames[f"B{i:02d}"] = pd.DataFrame({
            "close": p, "adj_close": p, "adj_high": p * (1 + np.abs(rng.normal(0, 0.01, last))),
            "adj_low": p * (1 - np.abs(rng.normal(0, 0.01, last))), "adj_volume": rng.lognormal(13, 0.3, last),
        }, index=dates[:last])

    # --- capital (quarterly, lagged), macro (daily), sentiment (quarterly) ----------
    q_ends = np.arange(0, n_days, 63)
    capital = np.full((n_banks, n_days, len(CAPITAL_FEATURES)), np.nan)
    sentiment = np.full((n_banks, n_days, len(SENTIMENT_FEATURES)), np.nan)
    base_cap = np.array([9, 13, 0.8, 0.4, 60, 1.0, 3.2, 0.35, 0.06, 80, 0.02, 0.05, 0.05])
    for i in range(n_banks):
        prev = 0.0
        for q in q_ends:
            r = risk[i, q:q + 63].mean()
            vec = base_cap + rng.normal(0, 0.05, len(base_cap)) * base_cap
            vec[[0, 1, 5, 6]] -= 0.4 * r              # capital/earnings erode with risk
            vec[[2, 3, 7, 11]] += 0.15 * r            # NPLs, uninsured share, unrealised losses rise
            pub = min(q + 30, n_days)                 # published ~30 trading days later
            capital[i, pub:q + 63 + 30] = vec
            if i % 2 == 0:                            # half the banks have transcript coverage
                tone = 0.3 - 0.25 * r + rng.normal(0, 0.05)
                sentiment[i, pub:q + 63 + 30] = [tone, 0.1 + 0.1 * r, tone - 0.05, tone - prev]
                prev = tone
    macro = np.stack([15 + 10 * stress, 1 - 0.3 * stress, 1.5 - 0.2 * stress, 2 + stress,
                      np.zeros(n_days), stress - 0.5, stress, np.full(n_days, -5.0)], axis=1)
    assert macro.shape[1] == len(MACRO_FEATURES)

    banks = [BankSpec(f"B{i:02d}", f"B{i:02d}", 1000 + i, f"Synthetic Bank {i}", failure_dates.get(i),
                      f"B{i:02d}" if i % 2 == 0 else None) for i in range(n_banks)]
    cfg.data.min_history_days = min(cfg.data.min_history_days, 30)
    return assemble_panel(cfg, banks, frames, capital, macro, sentiment, dates)
