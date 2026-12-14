"""Deterministic MiniMol surrogate: one dropout-off pass through the MC surrogate's machinery."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter
from torch import nn

from activelearning.acquisition.config import AcquisitionConfig
from activelearning.acquisition.mc_pprop_ucb import PPropMean
from activelearning.applications.molecules.mc_dropout_minimol import (
    DeterministicMiniMolSurrogate,
    MCDropoutMiniMolSurrogate,
)
from activelearning.surrogate.config import SurrogateConfig
from activelearning.utils.types import Candidate

_PATHS = dict(state_path="a.pt", package_path=".", hitrate_params="p.json",
              score_pprop_table="t.df")
_GRID = np.linspace(-2.0, 12.0, 140_001)
#: Rises to pProp 6 and falls after, as the hit-rate mapping does past its peak.
_TABLE = np.exp(-((_GRID - 6.0) ** 2) / 8.0)
SMILES = ["C", "CC", "bad", "CCCC", "CCCCC"]


class _Net(nn.Module):
    """Length of the SMILES, through a dropout layer that would visibly change it."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.dropout = nn.Dropout(0.5)

    def forward(self, batch):
        return self.dropout(batch["features"] * self.scale)


def _build(cls, **kwargs):
    """A surrogate with a stand-in network; 'bad' is a SMILES the featurizer rejects."""

    def featurize(smiles):
        if "bad" in smiles:
            raise ValueError("bad")
        return [float(len(s)) for s in smiles]

    surrogate = cls(**_PATHS, **kwargs)
    surrogate._model = _Net()
    surrogate._trunk_module = SimpleNamespace(
        featurize_raw=featurize,
        collate=lambda g: {"features": torch.tensor(g), "batch_indices": None},
    )
    surrogate._stats = {"mean": 1.0, "std": 0.5}
    surrogate._y_table = (_GRID, _TABLE)
    surrogate._enable_dropout()
    return surrogate


EXPECTED = np.array([1.5, 2.0, np.nan, 3.0, 3.5])


def test_one_pass_without_dropout_is_the_network_output_in_every_path():
    surrogate = _build(DeterministicMiniMolSurrogate, batch_size=2)
    assert surrogate.live_dropout_modules == 0
    for passes in (surrogate.sample_training_pprop(SMILES), surrogate.pool_samples_pprop(SMILES)):
        assert passes.shape == (1, len(SMILES))
        np.testing.assert_allclose(passes[0], EXPECTED, rtol=1e-6)


def test_the_parent_is_unchanged_and_still_stochastic():
    surrogate = _build(MCDropoutMiniMolSurrogate, batch_size=2)
    assert surrogate.live_dropout_modules == 1
    assert surrogate.sample_training_pprop(["CCCC"]).std() > 0
    with pytest.raises(ValueError, match="at least 2"):
        MCDropoutMiniMolSurrogate(**_PATHS, train_passes=1, copies=1)


def test_the_latent_spread_is_zero_and_the_total_is_the_noise():
    surrogate = _build(DeterministicMiniMolSurrogate, noise_std=0.1)
    assert surrogate.predict_encoded(["C", "CC"])["std"] == [0.0, 0.0]
    total = surrogate.predict_encoded(["C", "CC"], observation_noise=True)["std"]
    assert total == pytest.approx([0.1, 0.1])


def test_training_reward_and_pool_score_agree():
    acquisition = PPropMean()
    acquisition.update(_build(DeterministicMiniMolSurrogate))
    candidates = [Candidate(x=s) for s in SMILES]
    values, logs = acquisition.score_with_log(candidates)
    assert values == pytest.approx(acquisition.score(candidates))
    expected = np.interp(np.nan_to_num(EXPECTED), _GRID, _TABLE)
    expected[2] = 0.0
    assert values == pytest.approx(expected, rel=1e-5)
    assert logs[2] == -math.inf
    np.testing.assert_allclose(acquisition.predicted_pprop(candidates), EXPECTED, rtol=1e-6)


def test_pass_counts_are_refused():
    with pytest.raises(TypeError, match="train_passes"):
        DeterministicMiniMolSurrogate(**_PATHS, train_passes=50)


def test_the_configs_build():
    surrogate = TypeAdapter(SurrogateConfig).validate_python(
        {"type": "DeterministicMiniMolSurrogate", **_PATHS}
    ).build()
    assert isinstance(surrogate, DeterministicMiniMolSurrogate)
    assert (surrogate.train_passes, surrogate.pool_passes, surrogate.copies) == (1, 1, 1)
    acquisition = TypeAdapter(AcquisitionConfig).validate_python({"type": "PPropMean"}).build()
    assert acquisition.kappa == 0.0
    assert acquisition.log_score_column == "score_pprop_mean_log"
