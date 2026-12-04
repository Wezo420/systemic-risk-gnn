"""Shared fixtures. Every test runs offline on CPU with synthetic data."""

import os

os.environ["USE_CUDA"] = "0"   # deterministic, CI-compatible

import numpy as np
import pytest
import torch

from systemic_risk.config import get_config
from systemic_risk.data.synthetic import make_synthetic_panel


@pytest.fixture(scope="session")
def panel():
    return make_synthetic_panel(n_banks=10, n_days=900, seed=1)


@pytest.fixture
def cfg():
    c = get_config()
    c.train.device = "cpu"
    return c


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)
    torch.manual_seed(0)
