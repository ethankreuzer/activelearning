"""pProp-scale MC-dropout UCB: the score identity, the two sampling paths, config parsing."""

import math

import numpy as np
import pytest
from pydantic import TypeAdapter

from activelearning.acquisition.config import AcquisitionConfig
from activelearning.acquisition.mc_pprop_ucb import MCDropoutPPropUCB
from activelearning.utils.types import Candidate

#: A stand-in for the hit-rate mapping: strictly increasing and convex, as the real one is
#: where the molecules sit, so mapping the moments and mapping each pass differ.
_GRID = np.linspace(-2.0, 12.0, 140_001)
_TABLE = np.exp(_GRID) / 1000.0


class _Surrogate:
    """The four methods the acquisition requires, with fixed draws."""

    def __init__(self, pprop_passes=None):
        self.training_calls = 0
        self._passes = (
            np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            if pprop_passes is None
            else np.asarray(pprop_passes, dtype=np.float32)
        )

    def predict_pprop_moments(self, smiles):
        values = self._passes.astype(np.float64)
        return values.mean(axis=0), values.std(axis=0)

    def sample_training_pprop(self, smiles):
        self.training_calls += 1
        return self._passes

    def to_y_double(self, pprop):
        return np.interp(pprop, _GRID, _TABLE)

    def peak_pprop(self):
        return float(_GRID[-1])


CANDIDATES = [Candidate(x="C"), Candidate(x="CCO")]


def _updated(kappa, **kwargs):
    acquisition, surrogate = MCDropoutPPropUCB(kappa=kappa), _Surrogate(**kwargs)
    acquisition.update(surrogate)
    return acquisition, surrogate


def _expected(kappa, passes=((1.0, 2.0), (3.0, 4.0))):
    values = np.asarray(passes, dtype=np.float32).astype(np.float64)
    ucb = values.mean(axis=0) + kappa * values.std(axis=0)
    return np.interp(ucb, _GRID, _TABLE)


def test_score_maps_the_moments_once_and_reads_the_kept_draws():
    acquisition, surrogate = _updated(2.0)
    assert acquisition.score(CANDIDATES) == pytest.approx(_expected(2.0))
    assert surrogate.training_calls == 0


def test_kappa_zero_is_the_mapped_mean_not_the_mean_of_mapped_passes():
    acquisition, _ = _updated(0.0)
    scored = acquisition.score(CANDIDATES)
    assert scored == pytest.approx(_expected(0.0))
    # The y-scale class would average the mapped passes, which Jensen makes strictly larger.
    per_pass = np.interp(np.array([[1.0, 2.0], [3.0, 4.0]]), _GRID, _TABLE).mean(axis=0)
    assert (per_pass > np.asarray(scored)).all()


def test_score_with_log_draws_fresh_passes_and_logs_the_same_values():
    acquisition, surrogate = _updated(3.0)
    values, logs = acquisition.score_with_log(CANDIDATES)
    assert surrogate.training_calls == 1
    assert values == pytest.approx(_expected(3.0))
    assert logs == pytest.approx([math.log(v) for v in values])


def test_kappa_raises_the_score_monotonically():
    scores = [_updated(k)[0].score(CANDIDATES) for k in (0.0, 1.0, 5.0)]
    for lower, higher in zip(scores, scores[1:]):
        assert all(h > l for l, h in zip(lower, higher))


class _PeakedSurrogate(_Surrogate):
    """A mapping that rises to pProp 3 and then falls, as the real one does past its peak."""

    def to_y_double(self, pprop):
        return np.exp(-((np.asarray(pprop) - 3.0) ** 2))

    def peak_pprop(self):
        return 3.0


@pytest.mark.parametrize("method", ["score", "score_with_log"])
def test_the_bonus_is_capped_at_the_peak_so_it_never_lowers_a_score(method):
    # Means 2 and 3, SD 1 each: kappa 5 puts both far past the peak.
    acquisition = MCDropoutPPropUCB(kappa=5.0)
    acquisition.update(_PeakedSurrogate())
    result = getattr(acquisition, method)(CANDIDATES)
    values = result if method == "score" else result[0]
    assert values == pytest.approx([1.0, 1.0])


def test_a_rejected_molecule_scores_zero_so_its_log_is_minus_infinity():
    acquisition, _ = _updated(2.0, pprop_passes=[[1.0, np.nan], [3.0, np.nan]])
    values, logs = acquisition.score_with_log(CANDIDATES)
    assert values[1] == 0.0
    assert logs[1] == -math.inf


def test_empty_input_is_allowed():
    acquisition, _ = _updated(1.0)
    assert acquisition.score([]) == []
    assert acquisition.score_with_log([]) == ([], [])


def test_negative_kappa_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        MCDropoutPPropUCB(kappa=-1.0)


def test_a_surrogate_without_the_pprop_methods_is_refused():
    class _YScaleOnly:
        def sample_training(self, smiles):
            return np.zeros((2, 1))

    with pytest.raises(TypeError, match="sample_training_pprop"):
        MCDropoutPPropUCB(kappa=1.0).update(_YScaleOnly())


def test_scoring_without_a_surrogate_is_refused():
    with pytest.raises(RuntimeError, match="was not updated"):
        MCDropoutPPropUCB(kappa=1.0).score(CANDIDATES)


def test_config_builds_the_acquisition():
    built = TypeAdapter(AcquisitionConfig).validate_python(
        {"type": "MCDropoutPPropUCB", "kappa": 2.0}
    ).build()
    assert isinstance(built, MCDropoutPPropUCB)
    assert built.kappa == 2.0
    assert built.log_score_column == "score_pprop_ucb_log"
