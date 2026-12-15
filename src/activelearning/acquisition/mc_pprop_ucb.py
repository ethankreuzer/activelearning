"""Upper confidence bound on the **pProp** scale, for an MC-dropout MiniMol surrogate.

Why not :class:`~activelearning.acquisition.mc_ucb.MCDropoutUCB`, which forms the same thing on
``y``: the surrogate maps every pass through the hit-rate model ``g`` before taking moments, and
``g`` is steeply convex where the molecules are, so ``SD_y = g'(pProp) * SD_pProp`` with
``g' ∝ y``. On the 83,811-molecule prior set that makes ``log SD_y`` 98% explained by
``log mean_y`` (R^2 0.977), i.e. ``mean + kappa * SD`` is ``mean * (1 + 0.4 kappa)`` -- a
rescaling that the per-kappa beta recalibration absorbs. On pProp the same passes give R^2 0.524.
See section 7 of ``MINIMOL_UCB_KLADDER_PLAN.md``.

So the score is

    ucb = mean_pProp + kappa * SD_pProp      (moments on the network's own output scale)
    ucb = min(ucb, peak of g)                (g falls past its peak, near pProp 6.32)
    value = g(ucb)                           (mapped through the hit-rate model ONCE)

The single, final mapping is what keeps the reward in hit-rate units, so ``K`` -- the reward
ratio between the prior set's 99th-percentile and median molecule -- means the same here as for
the GP arms. Mapping each pass and then averaging, as the ``y``-scale class does, is the thing
being avoided.

A molecule the featurizer rejected is ``nan`` in every pass and scores ``0.0``, whose log is
``-inf`` and is then floored, exactly as on the ``y`` scale.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Optional

import numpy as np

from activelearning.acquisition.acquisition import Acquisition, log_of_scores
from activelearning.surrogate.surrogate import Surrogate
from activelearning.utils.types import Candidate, Observation

__all__ = ["MCDropoutPPropUCB", "PPropMean"]

_CostWeighting = Callable[[list[float], list[Candidate]], list[float]]

#: What the surrogate must provide beyond the plain :class:`Surrogate` contract.
_REQUIRED = (
    "sample_training_pprop",
    "predict_pprop_moments",
    "to_y_double",
    "peak_pprop",
)


class MCDropoutPPropUCB(Acquisition):
    """``g(min(mean_pProp + kappa * SD_pProp, peak))`` from an MC-dropout surrogate's pProp passes.

    :meth:`score` reads the surrogate's kept pool draws, so it agrees exactly with the saved
    pProp samples. :meth:`score_with_log`, which the S3-GFN sampler uses for the training reward
    and the reward calibration, draws fresh training passes.

    Parameters
    ----------
    kappa : float
        Weight of the pProp-scale standard deviation. Finite and non-negative. Note that a
        kappa here is not comparable with one on the ``y`` scale: the units differ.
    """

    log_score_column: ClassVar[str] = "score_pprop_ucb_log"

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
        """Attach a surrogate that can provide pProp passes and the hit-rate mapping."""
        missing = [name for name in _REQUIRED if not callable(getattr(surrogate, name, None))]
        if missing:
            raise TypeError(
                f"MCDropoutPPropUCB needs a surrogate with {', '.join(f'{n}()' for n in missing)}; "
                f"got {type(surrogate).__name__}."
            )
        super().update(surrogate, observations)

    def score(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[_CostWeighting] = None,
    ) -> list[float]:
        """Score from the surrogate's kept pProp draws for each molecule."""
        cand_list = list(candidates)
        if not cand_list:
            return []
        mean, std = self._attached().predict_pprop_moments(
            [str(c.x) for c in cand_list]
        )
        values = self._combine(mean, std)
        return values if cost_weighting is None else cost_weighting(values, cand_list)

    def predicted_value(self, candidates: Iterable[Candidate]) -> list[float]:
        """Return each molecule's mean predicted pProp; ``nan`` if it was rejected.

        This is the value ``DiverseStratifiedSelector`` bands by. On this surrogate it is
        pProp, so its band edges are on the pProp scale.
        """
        smiles = [str(c.x) for c in candidates]
        if not smiles:
            return []
        mean, _ = self._attached().predict_pprop_moments(smiles)
        return np.asarray(mean, dtype=np.float64).tolist()

    def score_with_log(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[_CostWeighting] = None,
    ) -> tuple[list[float], list[float]]:
        """Score from fresh training passes; the logs are of the unweighted scores."""
        cand_list = list(candidates)
        if not cand_list:
            return [], []
        samples = self._attached().sample_training_pprop(
            [str(c.x) for c in cand_list]
        ).astype(np.float64)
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
            raise RuntimeError("MCDropoutPPropUCB was not updated with a surrogate.")
        return self.surrogate

    def _combine(self, mean: np.ndarray, std: np.ndarray) -> list[float]:
        """``g(min(mean + kappa * std, peak))``, with a rejected molecule scored ``0.0``.

        The cap stops the uncertainty bonus from ever lowering a score.
        """
        ucb = np.asarray(mean, dtype=np.float64) + self.kappa * np.asarray(
            std, dtype=np.float64
        )
        rejected = np.isnan(ucb)
        ucb = np.minimum(ucb, self._attached().peak_pprop())
        values = self._attached().to_y_double(np.where(rejected, 0.0, ucb))
        values = np.where(rejected, 0.0, values)
        return values.tolist()


class PPropMean(MCDropoutPPropUCB):
    """``g(min(mean_pProp, peak))``: the greedy score, with no uncertainty term.

    The ``kappa = 0`` case under its own name and column, for a surrogate that makes one
    deterministic prediction per molecule. Exploration then comes from the sampler alone.
    """

    log_score_column: ClassVar[str] = "score_pprop_mean_log"

    def __init__(self) -> None:
        super().__init__(kappa=0.0)
