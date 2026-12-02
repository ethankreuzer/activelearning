"""MC-dropout UCB: the score identity, the two sampling paths, and config parsing."""

import math

import numpy as np
import pytest
from pydantic import TypeAdapter

from activelearning.acquisition.config import AcquisitionConfig
from activelearning.acquisition.mc_ucb import MCDropoutUCB
from activelearning.surrogate.config import SurrogateConfig
from activelearning.utils.types import Candidate


class _Surrogate:
    def __init__(self):
        self.training_calls = 0

    def predict(self, candidates):
        return {"mean": [0.1 * len(c.x) for c in candidates], "std": [0.01] * len(candidates)}

    def sample_training(self, smiles):
        self.training_calls += 1
        return np.array([[0.2] * len(smiles), [0.4] * len(smiles)], dtype=np.float32)


CANDIDATES = [Candidate(x="C"), Candidate(x="CCO")]


def _updated(kappa):
    acquisition, surrogate = MCDropoutUCB(kappa=kappa), _Surrogate()
    acquisition.update(surrogate)
    return acquisition, surrogate


def test_score_is_mean_plus_kappa_std_of_the_kept_prediction():
    acquisition, surrogate = _updated(5.0)
    assert acquisition.score(CANDIDATES) == pytest.approx([0.15, 0.35])
    assert surrogate.training_calls == 0
    assert acquisition.log_score(CANDIDATES) == pytest.approx([math.log(0.15), math.log(0.35)])


def test_score_with_log_uses_training_passes_and_unweighted_logs():
    acquisition, surrogate = _updated(10.0)
    values, logs = acquisition.score_with_log(
        CANDIDATES, cost_weighting=lambda scores, _: [s / 2 for s in scores]
    )
    assert surrogate.training_calls == 1
    assert values == pytest.approx([0.65, 0.65], rel=1e-6)
    assert logs == pytest.approx([math.log(1.3)] * 2, rel=1e-6)


def test_rejects_bad_kappa_and_a_surrogate_without_samples():
    with pytest.raises(ValueError):
        MCDropoutUCB(kappa=-1.0)
    with pytest.raises(TypeError):
        MCDropoutUCB(kappa=1.0).update(object())


def test_configs_parse_from_the_unions():
    acquisition = TypeAdapter(AcquisitionConfig).validate_python({"type": "MCDropoutUCB", "kappa": 5})
    assert acquisition.build().kappa == 5.0
    surrogate = TypeAdapter(SurrogateConfig).validate_python(
        {"type": "MCDropoutMiniMolSurrogate", "state_path": "a.pt", "package_path": ".",
         "hitrate_params": "p.json", "score_pprop_table": "t.df"}
    )
    assert (surrogate.train_passes, surrogate.pool_passes, surrogate.copies) == (50, 100, 10)
