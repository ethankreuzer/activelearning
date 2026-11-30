"""A surrogate that changes model once the training set outgrows the first one."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from activelearning.runtime import RuntimeContext
from activelearning.surrogate.surrogate import MultiFidelitySurrogate, Surrogate
from activelearning.utils.types import Candidate, Observation

_logger = logging.getLogger(__name__)


class SwitchingSurrogate(MultiFidelitySurrogate):
    """Fit ``initial`` while the data is small enough, then ``switched``.

    Both models are always fitted on every observation. The switch happens
    before the first fit with more than ``switch_above`` observations and is
    never reversed. Downstream components get the model in use from
    :meth:`active_surrogate`.

    Parameters
    ----------
    initial : Surrogate
        Model used up to and including ``switch_above`` observations.
    switched : VariationalGPSurrogate
        Model used from then on. It continues the initial model's fit-file
        numbering.
    switch_above : int
        Largest number of observations ``initial`` is fitted on.
    initial_reward_k, switched_reward_k : float
        Reward-calibration K to train the policy with under each model.
    """

    def __init__(
        self,
        initial: Surrogate,
        switched: Any,
        *,
        switch_above: int,
        initial_reward_k: float,
        switched_reward_k: float,
    ) -> None:
        self._initial: Surrogate | None = initial
        self._switched = switched
        self._active: Surrogate = initial
        self._switch_above = switch_above
        self._initial_reward_k = initial_reward_k
        self._switched_reward_k = switched_reward_k
        self._num_fits = 0

    @property
    def has_switched(self) -> bool:
        """Whether the second model has taken over."""
        return self._active is self._switched

    def bind_runtime_context(self, runtime_context: RuntimeContext) -> None:
        """Bind the runtime to this wrapper and both models."""
        super().bind_runtime_context(runtime_context)
        for model in (self._initial, self._switched):
            if model is not None:
                model.bind_runtime_context(runtime_context)

    def set_fidelity_confidences(self, confidences: dict[int, float]) -> None:
        """Pass fidelity confidences to both models."""
        for model in (self._initial, self._switched):
            if model is not None:
                model.set_fidelity_confidences(confidences)  # type: ignore[attr-defined]

    def updates_from_latest(self) -> bool:
        """Return false: every fit uses all observations."""
        return False

    def fit(self, observations: Iterable[Observation]) -> None:
        """Pick the model for this many observations and fit it on all of them."""
        observation_list = list(observations)
        if not observation_list:
            return
        if not self.has_switched and len(observation_list) > self._switch_above:
            self._switch(len(observation_list))
        self._active.fit(observation_list)
        self._num_fits += 1

    def _switch(self, num_observations: int) -> None:
        """Hand over to the second model and let go of the first."""
        _logger.info(
            "Surrogate switch before fit %d: %d observations exceed %d; %s "
            "replaces %s.",
            self._num_fits,
            num_observations,
            self._switch_above,
            type(self._switched).__name__,
            type(self._initial).__name__,
        )
        self._switched.set_first_fit_index(self._num_fits)
        self._active = self._switched
        # The exact GP's training data and solve caches live on the GPU. The
        # acquisition lets go of its own reference at its next update.
        self._initial = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def active_surrogate(self) -> Surrogate:
        """Return the model in use."""
        return self._active

    def reward_calibration_k(self) -> float:
        """Return the K that goes with the model in use."""
        return self._switched_reward_k if self.has_switched else self._initial_reward_k

    def is_fitted(self) -> bool:
        """Whether the model in use is fitted."""
        return self._active.is_fitted()

    def predict(self, candidates: Sequence[Candidate]) -> Mapping[str, Any]:
        """Predict with the model in use."""
        return self._active.predict(candidates)

    def get_fit_profiling(self) -> Mapping[str, float]:
        """Return the latest fit's profiling, marked with the model that made it."""
        return {
            **self._active.get_fit_profiling(),
            "profiling/surrogate/switching_is_switched": float(self.has_switched),
        }
