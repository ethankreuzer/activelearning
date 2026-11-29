"""Max-value entropy search acquisitions and their shared base.

:class:`_MaxValueEntropyBase` holds the machinery shared by every max-value
entropy acquisition: building the discrete candidate set used to sample the
max-value distribution, the sticky fallback to a bounded support when that
fails, and clamping negative information-gain estimates to zero.

:class:`QMaxValueEntropy` and :class:`QLowerBoundMaxValueEntropy` are the
single-fidelity variants. The multi-fidelity variants in
:mod:`activelearning.acquisition.botorch.botorch_multifidelity` build on the
same base.
"""

import logging
import warnings
from abc import abstractmethod
from types import MethodType
from typing import Any, Callable, ClassVar, Iterable, Literal, Mapping, Optional

import torch
from botorch.acquisition.max_value_entropy_search import (
    CLAMP_LB,
    qLowerBoundMaxValueEntropy as _qLBMES,
    qMaxValueEntropy as _qMES,
)

from activelearning.acquisition.botorch.botorch_acquisition import (
    QBatchBoTorchAcquisition,
)
from activelearning.acquisition.botorch.candidate_set import (
    CandidateSetSpec,
    TrainDataCandidateSetSpec,
)
from activelearning.acquisition.botorch.chunked_max_values import (
    MAX_VALUE_POSTERIOR_CHUNK_SIZE,
    ChunkedMaxValueSamplingMixin,
)
from activelearning.acquisition.botorch.log_space_gibbon import (
    LogOutputQLowerBoundMaxValueEntropy,
    LogSpaceQLowerBoundMaxValueEntropy,
    _log_output_compute_information_gain,
    information_gain_keeping_log,
)
from activelearning.runtime import RuntimeContext
from activelearning.surrogate.surrogate import Surrogate
from activelearning.utils.types import Candidate, Observation


_logger = logging.getLogger(__name__)

class _MaxValueEntropyBase(QBatchBoTorchAcquisition):
    """Shared base for max-value entropy acquisition functions.

    Implements the common constructor, ``update()``, and
    ``_build_botorch_acquisition()``. Subclasses implement
    :meth:`_construct_botorch_acquisition` to build the BoTorch object for a
    given candidate set. Information gain is theoretically non-negative.
    Scores are clamped to zero because finite-sample and floating-point error
    can produce negative estimates, and downstream weighted samplers require
    non-negative weights.

    This class is not intended to be instantiated directly.

    Parameters
    ----------
    candidate_set_spec : CandidateSetSpec
        Specification describing how to build the discrete candidate set used
        to approximate the max-value distribution.
    num_mv_samples : int, default=10
        Number of samples drawn to approximate the max-value distribution.
    **kwargs
        Forwarded to :class:`QBatchBoTorchAcquisition`.
    """

    _display_name: ClassVar[str] = "MES"

    def __init__(
        self,
        *,
        candidate_set_spec: CandidateSetSpec,
        num_mv_samples: int = 10,
        **kwargs: Any,
    ) -> None:
        if num_mv_samples <= 0:
            raise ValueError(f"num_mv_samples must be > 0, got {num_mv_samples}")

        super().__init__(**kwargs)
        self._candidate_set_spec = candidate_set_spec
        self._num_mv_samples = num_mv_samples
        self._fallback_active = False
        self._fallback_error: str | None = None
        self._candidate_set_record: dict[str, Any] | None = None
        self._candidate_set_unreported = False

    def get_resolved_settings(self) -> dict[str, Any]:
        """Return what the built acquisition computes with, beyond its config.

        Returns
        -------
        result : dict[str, Any]
            Empty before :meth:`update`. Per-round values -- the candidate set
            and the sampled max values -- are not settings and are left out.
        """
        if self._botorch_acqf is None:
            return {}
        acqf = self._botorch_acqf
        acqf_class = type(acqf)
        information_gain = getattr(acqf, "_compute_information_gain", None)
        function = getattr(information_gain, "__func__", information_gain)
        settings = {
            "acquisition_class": f"{type(self).__module__}.{type(self).__name__}",
            "botorch_class": f"{acqf_class.__module__}.{acqf_class.__name__}",
            "information_gain": (
                None
                if function is None
                else f"{function.__module__}.{function.__qualname__}"
            ),
            "use_gumbel": getattr(acqf, "use_gumbel", None),
            "num_mv_samples": getattr(acqf, "num_mv_samples", None),
            "maximize": self.maximize,
            "target_fidelity_value": self._resolved_target_fidelity_value,
            "score_chunk_size": self._score_chunk_size,
            "variance_clamp_lower_bound": CLAMP_LB,
            # None means BoTorch draws them from one posterior over the support.
            "max_value_posterior_chunk_size": (
                MAX_VALUE_POSTERIOR_CHUNK_SIZE
                if isinstance(acqf, ChunkedMaxValueSamplingMixin)
                else None
            ),
        }
        return settings

    def drain_round_diagnostics(
        self, *, include_figures: bool, max_points: int
    ) -> tuple[dict[str, int | float], dict[str, Any]]:
        """Return the size of the support the max values were sampled from.

        Parameters
        ----------
        include_figures : bool
            Ignored; there are no figures.
        max_points : int
            Ignored.

        Returns
        -------
        tuple[dict[str, int | float], dict[str, Any]]
            Metrics under ``acquisition/candidate_set/``, reported once for each
            build, and no figures.
        """
        del include_figures, max_points
        record = self._candidate_set_record
        if record is None or not self._candidate_set_unreported:
            return {}, {}
        self._candidate_set_unreported = False
        metrics: dict[str, int | float] = {
            "acquisition/candidate_set/support_size": record["support_size"],
            "acquisition/candidate_set/capped": int(record["kind"] == "capped"),
            "acquisition/candidate_set/fallback_used": int(
                record["kind"] == "fallback"
            ),
        }
        if record["sampled_size"] is not None:
            metrics["acquisition/candidate_set/sampled_size"] = record["sampled_size"]
        return metrics, {}

    def get_state_dict(self) -> Optional[dict[str, Any]]:
        """Return the sampled max values, or ``None`` before :meth:`update`.

        They are drawn from the global random generator each time the BoTorch
        object is built. For GIBBON they are its only random part, so with the
        same surrogate they reproduce its scores. qMES draws more than these.

        Returns
        -------
        result : Optional[dict[str, Any]]
            ``posterior_max_values`` as nested lists of floats, and
            ``candidate_set``: the sizes and kind of the support they were
            sampled from, with the error that forced a fallback.
        """
        if self._botorch_acqf is None:
            return None
        values = self._botorch_acqf.posterior_max_values
        state = {"posterior_max_values": values.detach().cpu().tolist()}
        if self._candidate_set_record is not None:
            state["candidate_set"] = dict(self._candidate_set_record)
        return state

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Replace the sampled max values with saved ones.

        Call :meth:`update` with the restored surrogate first. It draws new
        values, which this then replaces; the next update draws again.

        Parameters
        ----------
        state_dict : Mapping[str, Any]
            A state returned by :meth:`get_state_dict`. Other keys are ignored.

        Raises
        ------
        RuntimeError
            If :meth:`update` has not been called.
        ValueError
            If the saved values do not have the shape this acquisition draws,
            as when ``num_mv_samples`` differs.
        """
        acqf = self._require_botorch_acqf()
        current = acqf.posterior_max_values
        saved = torch.tensor(
            state_dict["posterior_max_values"],
            dtype=current.dtype,
            device=current.device,
        )
        if saved.shape != current.shape:
            raise ValueError(
                f"Saved max values have shape {tuple(saved.shape)}, but this "
                f"acquisition draws {tuple(current.shape)}."
            )
        acqf.posterior_max_values = saved

    def bind_runtime_context(self, runtime_context: RuntimeContext) -> None:
        """Bind runtime context to this acquisition and its candidate set spec."""
        super().bind_runtime_context(runtime_context)
        self._candidate_set_spec.bind_runtime_context(runtime_context)

    def update(
        self,
        surrogate: Surrogate,
        observations: Optional[Iterable[Observation]] = None,
    ) -> None:
        """Update the candidate set spec with current observations, then update the base.

        The candidate set (used to approximate the max-value distribution) is
        refreshed each round from the latest observations before the BoTorch
        acquisition object is rebuilt.

        Parameters
        ----------
        surrogate : Surrogate
            The fitted surrogate model for the current round.
        observations : Iterable[Observation], optional
            Current observations forwarded to the candidate set spec and base.
        """
        if observations is not None:
            obs_list = list(observations)
            self._candidate_set_spec.update(obs_list)
            super().update(surrogate, obs_list)
        else:
            super().update(surrogate, observations)

    def _build_botorch_acquisition(self) -> Any:
        if self._botorch_surrogate is None:
            raise RuntimeError(
                f"{self.__class__.__name__} not updated with surrogate before building acquisition."
            )

        # Dropped first, so a failed build cannot leave last round's record.
        self._candidate_set_record = None

        if self._fallback_active:
            candidate_set = self._build_fallback_candidate_set()
            return self._construct_and_record(candidate_set, "fallback")

        capped = self._capped_candidate_set()
        if capped is not None:
            return self._construct_and_record(capped, "capped")

        candidate_set: torch.Tensor | None = None
        retry_info: tuple[str, str, int] | None = None
        try:
            candidate_set = self._candidate_set_spec.build(
                self._botorch_surrogate,
                target_fidelity_value=self._resolved_target_fidelity_value,
            )
            return self._construct_and_record(candidate_set, "full")
        except (torch.OutOfMemoryError, MemoryError, RuntimeError, ValueError) as error:
            if not self._is_retryable_error(error):
                raise
            if not isinstance(self._candidate_set_spec, TrainDataCandidateSetSpec):
                raise

            original_support_size = (
                candidate_set.shape[0]
                if candidate_set is not None
                else self._candidate_set_spec.observation_count
            )
            retry_info = (
                type(error).__name__,
                str(error),
                original_support_size,
            )
            del candidate_set

        if retry_info is None:
            raise RuntimeError(
                f"{self._display_name} candidate support retry state was not set."
            )
        error_type, error_message, original_support_size = retry_info
        self._fallback_active = True
        self._fallback_error = (
            f"{error_type} on the full support of {original_support_size}: "
            f"{error_message}"
        )
        if self._botorch_surrogate.device.type == "cuda":
            torch.cuda.empty_cache()
        message = (
            f"{self._display_name} candidate support failed with "
            f"{error_type}: {error_message}. Retrying with "
            f"full support size {original_support_size} using "
            f"{self._candidate_set_spec.fallback_size} deterministic "
            "fidelity/target-stratified observations."
        )
        # Logged as well: a Python warning is easy to lose in a job's output.
        _logger.warning(message)
        warnings.warn(message, UserWarning, stacklevel=2)
        return self._construct_and_record(
            self._build_fallback_candidate_set(), "fallback"
        )

    def _construct_and_record(
        self,
        candidate_set: torch.Tensor,
        kind: Literal["full", "capped", "fallback"],
    ) -> Any:
        """Build the BoTorch object, then record what its support was."""
        acqf = self._construct_botorch_acquisition(candidate_set)
        sampled = getattr(acqf, "candidate_set", None)
        self._candidate_set_record = {
            "kind": kind,
            # The rows chosen here, and the rows BoTorch samples over once it
            # has appended the model's training inputs to them.
            "support_size": int(candidate_set.shape[0]),
            "sampled_size": (
                int(sampled.shape[-2]) if isinstance(sampled, torch.Tensor) else None
            ),
            "fallback_error": self._fallback_error if kind == "fallback" else None,
        }
        self._candidate_set_unreported = True
        return acqf

    @abstractmethod
    def _construct_botorch_acquisition(self, candidate_set: torch.Tensor) -> Any:
        """Construct the BoTorch acquisition object for a support tensor.

        Parameters
        ----------
        candidate_set : torch.Tensor
            Encoded discrete support used to sample the max-value distribution.

        Returns
        -------
        result : Any
            The BoTorch acquisition object.
        """

    def _capped_candidate_set(self) -> torch.Tensor | None:
        """Build the support a deliberate ``max_support_size`` cap asks for.

        A train-data support is the whole training set, so an arm fitted to
        300,000 molecules would sample its max values from a support six times
        the one a 50,000-molecule arm uses, and the two arms' acquisition values
        would not be comparable. ``max_support_size`` pins the support size
        instead, using the same deterministic fidelity/target-stratified
        selection the out-of-memory retry uses -- but chosen up front, so
        ``_fallback_active`` keeps meaning "the full support failed" and a study
        that treats that as disqualifying still can.

        Returns
        -------
        torch.Tensor or None
            The capped support, or ``None`` when no cap applies and the full
            support should be built.
        """
        spec = self._candidate_set_spec
        if not isinstance(spec, TrainDataCandidateSetSpec):
            return None
        cap = spec.max_support_size
        if cap is None or spec.observation_count <= cap:
            return None
        assert self._botorch_surrogate is not None
        _logger.info(
            "%s: capping the candidate support at %d of %d observations.",
            self._display_name,
            cap,
            spec.observation_count,
        )
        return spec.build_fallback(
            self._botorch_surrogate,
            maximize=self.maximize,
            target_fidelity_value=self._resolved_target_fidelity_value,
            size=cap,
        )

    def _build_fallback_candidate_set(self) -> torch.Tensor:
        """Build the bounded support after full-support recovery activates."""
        if not isinstance(self._candidate_set_spec, TrainDataCandidateSetSpec):
            raise RuntimeError(
                f"{self._display_name} fallback requires a train-data candidate set."
            )
        assert self._botorch_surrogate is not None
        return self._candidate_set_spec.build_fallback(
            self._botorch_surrogate,
            maximize=self.maximize,
            target_fidelity_value=self._resolved_target_fidelity_value,
        )

    @staticmethod
    def _is_retryable_error(error: Exception) -> bool:
        """Return whether a max-value entropy construction error has a supported retry."""
        return (
            isinstance(error, (torch.OutOfMemoryError, MemoryError))
            or (
                isinstance(error, ValueError)
                and "f(a) and f(b) must have different signs" in str(error)
            )
            or (
                isinstance(error, RuntimeError)
                and (
                    "DefaultCPUAllocator: can't allocate memory" in str(error)
                    or "DefaultCPUAllocator: not enough memory" in str(error)
                )
            )
        )

    def _score_encoded(self, X: torch.Tensor) -> list[float]:
        """Evaluate information gain and clamp negative estimates to zero.

        Log-scale scores are returned unclamped, since they are negative by
        construction.
        """
        scores = super()._score_encoded(X)
        if self.score_scale == "log":
            return scores
        return [max(0.0, score) for score in scores]


class QMaxValueEntropy(_MaxValueEntropyBase):
    """Single-fidelity q-Max-Value Entropy Search (qMES).

    Estimates, by Monte Carlo, the information gain about the maximum
    objective value from observing a candidate. Use it when the oracle has a
    single fidelity; for several fidelities use
    :class:`~activelearning.acquisition.botorch.botorch_multifidelity.QMultiFidelityMaxValueEntropy`.

    Parameters
    ----------
    candidate_set_spec : CandidateSetSpec
        Specification describing how to build the discrete candidate set used
        to approximate the max-value distribution.
    num_fantasies : int, default=16
        Number of fantasy models. Only used when BoTorch fantasizes over
        pending points.
    num_mv_samples : int, default=10
        Number of max-value samples.
    num_y_samples : int, default=128
        Number of outcome samples per max-value sample.
    **kwargs
        Forwarded to :class:`QBatchBoTorchAcquisition`.
    """

    def __init__(
        self,
        *,
        candidate_set_spec: CandidateSetSpec,
        num_fantasies: int = 16,
        num_mv_samples: int = 10,
        num_y_samples: int = 128,
        **kwargs: Any,
    ) -> None:
        if num_fantasies <= 0:
            raise ValueError(f"num_fantasies must be > 0, got {num_fantasies}")
        if num_y_samples <= 0:
            raise ValueError(f"num_y_samples must be > 0, got {num_y_samples}")

        super().__init__(
            candidate_set_spec=candidate_set_spec,
            num_mv_samples=num_mv_samples,
            **kwargs,
        )
        self._num_fantasies = num_fantasies
        self._num_y_samples = num_y_samples

    def _construct_botorch_acquisition(self, candidate_set: torch.Tensor) -> Any:
        """Construct the BoTorch qMES object for a support tensor."""
        return _qMES(
            model=self._botorch_surrogate.get_model(),  # type: ignore[union-attr]
            candidate_set=candidate_set,
            num_fantasies=self._num_fantasies,
            num_mv_samples=self._num_mv_samples,
            num_y_samples=self._num_y_samples,
            maximize=self.maximize,
        )


class QLowerBoundMaxValueEntropy(_MaxValueEntropyBase):
    """Single-fidelity lower-bound q-Max-Value Entropy Search (GIBBON).

    A cheaper approximation of :class:`QMaxValueEntropy` that replaces the
    Monte Carlo information-gain estimate with a closed-form lower bound.

    Parameters
    ----------
    candidate_set_spec : CandidateSetSpec
        Specification describing how to build the discrete candidate set used
        to approximate the max-value distribution.
    num_mv_samples : int, default=10
        Number of max-value samples.
    log_space : bool, default=False
        If True, evaluate the information gain in log space
        (:class:`~activelearning.acquisition.botorch.log_space_gibbon.LogSpaceQLowerBoundMaxValueEntropy`).
        Scores keep BoTorch's scale but no longer underflow to exactly zero
        when the max-value samples lie far above the posterior mean.
    log_output : bool, default=False
        If True, return the natural log of the (log-space) information gain
        (:class:`~activelearning.acquisition.botorch.log_space_gibbon.LogOutputQLowerBoundMaxValueEntropy`).
        Scores are negative and never underflow; ``score_scale`` is ``"log"``.
        Implies ``log_space``.
    **kwargs
        Forwarded to :class:`QBatchBoTorchAcquisition`.
    """

    log_score_column: ClassVar[str] = "log_gibbon"

    def __init__(
        self,
        *,
        candidate_set_spec: CandidateSetSpec,
        num_mv_samples: int = 10,
        log_space: bool = False,
        log_output: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            candidate_set_spec=candidate_set_spec,
            num_mv_samples=num_mv_samples,
            **kwargs,
        )
        self._log_space = log_space or log_output
        self._log_output = log_output

    @property
    def score_scale(self) -> Literal["value", "log"]:
        """Return ``"log"`` when ``log_output`` is enabled."""
        return "log" if self._log_output else "value"

    def log_score(self, candidates: Iterable[Candidate]) -> list[float]:
        """Return log GIBBON, computed without exponentiating first.

        The current BoTorch object is reused, so the max-value samples are the
        ones :meth:`score` uses; building a second object would draw new ones.
        Only its information-gain method is swapped for the duration of the
        call. The result stays finite where the value-scale score underflows.

        Parameters
        ----------
        candidates : Iterable[Candidate]
            Candidates to score one by one.

        Returns
        -------
        result : list[float]
            Log information gain of each candidate, in input order.
        """
        acqf = self._botorch_acqf
        if acqf is None or self._log_output:
            return super().log_score(candidates)
        acqf._compute_information_gain = MethodType(
            _log_output_compute_information_gain, acqf
        )
        # Puts score() on the log scale, so negative values are not clamped.
        self._log_output = True
        try:
            return self.score(candidates)
        finally:
            self._log_output = False
            del acqf._compute_information_gain

    def score_with_log(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[
            Callable[[list[float], list[Candidate]], list[float]]
        ] = None,
    ) -> tuple[list[float], list[float]]:
        """Return :meth:`score` and unweighted log GIBBON from one pass.

        With ``log_space`` the log is computed beside the value from the same
        posterior, so it stays finite where the value underflows. Otherwise
        this falls back to the logarithm of the returned scores.

        Parameters
        ----------
        candidates : Iterable[Candidate]
            Candidates to score one by one.
        cost_weighting : callable, optional
            Passed to :meth:`score`. It does not affect the log.

        Returns
        -------
        result : tuple[list[float], list[float]]
            The scores exactly as :meth:`score` returns them, and the log
            information gain, both in input order.
        """
        acqf = self._botorch_acqf
        if acqf is None or self._log_output or not self._log_space:
            return super().score_with_log(candidates, cost_weighting)
        log_gains: list[torch.Tensor] = []
        acqf._compute_information_gain = MethodType(
            information_gain_keeping_log(log_gains), acqf
        )
        try:
            scores = self.score(candidates, cost_weighting=cost_weighting)
        finally:
            del acqf._compute_information_gain
        return scores, [
            value for chunk in log_gains for value in chunk.reshape(-1).tolist()
        ]

    def _construct_botorch_acquisition(self, candidate_set: torch.Tensor) -> Any:
        """Construct the BoTorch GIBBON object for a support tensor."""
        if self._log_output:
            acqf_class = LogOutputQLowerBoundMaxValueEntropy
        elif self._log_space:
            acqf_class = LogSpaceQLowerBoundMaxValueEntropy
        else:
            acqf_class = _qLBMES
        return acqf_class(
            model=self._botorch_surrogate.get_model(),  # type: ignore[union-attr]
            candidate_set=candidate_set,
            num_mv_samples=self._num_mv_samples,
            maximize=self.maximize,
        )
