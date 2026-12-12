import numpy as np
import pytest
import torch

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)

from pump_life_forecaster.data import build_landmarks, split_pumps  # noqa: E402
from pump_life_forecaster.sim import simulate_fleet  # noqa: E402
from pump_life_forecaster.train import MODEL_KINDS, train_model  # noqa: E402


@pytest.fixture(scope="session")
def fleet():
    return simulate_fleet()


@pytest.fixture(scope="session")
def splits(fleet):
    return split_pumps(fleet.n_pumps, fleet.config.seed)


@pytest.fixture(scope="session")
def models(fleet):
    """Each model is trained once per session."""
    return {kind: train_model(kind, fleet) for kind in MODEL_KINDS}


@pytest.fixture(scope="session")
def test_lm(fleet, splits, models):
    return build_landmarks(fleet, splits["test"], models["hazard"].standardizer)
