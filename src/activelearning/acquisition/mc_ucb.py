"""Upper confidence bound over the passes of an MC-dropout surrogate.

``score = mean + kappa * std``, with ``kappa`` the plain weight. This differs from
:class:`~activelearning.acquisition.botorch.botorch_analytic.UpperConfidenceBound`, which wraps
BoTorch's and works on a BoTorch model.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Optional

import numpy as np

from activelearning.acquisition.acquisition import Acquisition, log_of_scores
from activelearning.surrogate.surrogate import Surrogate
from activelearning.utils.types import Candidate, Observation

__all__ = ["MCDropoutUCB"]

_CostWeighting = Callable[[list[float], list[Candidate]], list[float]]


class MCDropoutUCB(Acquisition):
    """``mean + kappa * std`` from a surrogate that provides dropout samples.

    :meth:`score` reads ``surrogate.predict``, whose draws are kept per molecule, so it agrees
    exactly with the recorded mean and standard deviation. :meth:`score_with_log`, which the
    S3-GFN sampler uses for the training reward and the reward calibration, draws fresh training
    passes through ``surrogate.sample_training``.

    Parameters
    ----------
    kappa : float
        Weight of the standard deviation. Must be finite and non-negative.
    """

    log_score_column: ClassVar[str] = "score_ucb_log"

    def __init__(self, *, kappa: float) -> None:
        super().__init__()
        if not (math.isfinite(kappa) and kappa >= 0):
            raise ValueError(f"kappa must be a finite non-negative number; got {kappa}.")
        self.kappa = float(kappa)

    def update(
        self,
        surrogate: Surrogate,
        observations: Optional[Iterable[Observation]] = None,
    ) -> None:
        """Attach a surrogate that can provide training samples."""
        if not callable(getattr(surrogate, "sample_training", None)):
            raise TypeError(
                f"MCDropoutUCB needs a surrogate with sample_training(); got "
                f"{type(surrogate).__name__}."
            )
        super().update(surrogate, observations)

    def score(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[_CostWeighting] = None,
    ) -> list[float]:
        """Score from the surrogate's kept prediction of each molecule."""
        cand_list = list(candidates)
        if not cand_list:
            return []
        prediction = self._attached().predict(cand_list)
        values = self._combine(
            np.asarray(prediction["mean"]), np.asarray(prediction["std"])
        )
        return values if cost_weighting is None else cost_weighting(values, cand_list)

    def score_with_log(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[_CostWeighting] = None,
    ) -> tuple[list[float], list[float]]:
        """Score from fresh training passes; the logs are of the unweighted scores."""
        cand_list = list(candidates)
        if not cand_list:
            return [], []
        samples = self._attached().sample_training([str(c.x) for c in cand_list])
        samples = samples.astype(np.float64)
        values = self._combine(samples.mean(axis=0), samples.std(axis=0))
        logs = log_of_scores(values)
        if cost_weighting is not None:
            values = cost_weighting(values, cand_list)
        return values, logs

    def get_state_dict(self) -> Optional[dict[str, Any]]:
        """Return ``None``: updating draws nothing at random."""
        return None

    def _attached(self) -> Any:
        if self.surrogate is None:
            raise RuntimeError("MCDropoutUCB was not updated with a surrogate.")
        return self.surrogate

    def _combine(self, mean: np.ndarray, std: np.ndarray) -> list[float]:
        return (mean + self.kappa * std).tolist()
