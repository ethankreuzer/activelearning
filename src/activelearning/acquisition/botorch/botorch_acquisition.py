import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Iterable, Optional

import torch

from activelearning.acquisition.acquisition import Acquisition
from activelearning.surrogate.botorch_surrogate import BoTorchGPSurrogate
from activelearning.surrogate.surrogate import Surrogate, TargetFidelityProjector
from activelearning.utils.types import Candidate, Observation


class BoTorchAcquisitionBase(Acquisition, ABC):
    """Base class for BoTorch-backed acquisition functions.

    Provides shared infrastructure for all BoTorch-based acquisitions:
    - Surrogate management and validation
    - Candidate encoding and scoring, optionally in bounded chunks
    - Multi-fidelity and cost-aware support
    - BoTorch acquisition object lifecycle

    Subclasses implement specific acquisition logic by defining
    ``_build_botorch_acquisition()`` to construct the BoTorch acquisition
    and optionally ``_score_encoded()`` to customize how scores are computed.
    """

    # Overridden to True by multi-fidelity subclasses.
    _supports_multi_fidelity: ClassVar[bool] = False

    def __init__(
        self,
        *,
        maximize: bool = True,
        target_fidelity_value: Optional[float] = None,
        project_to_target_fidelity_fn: Optional[
            Callable[[torch.Tensor], torch.Tensor]
        ] = None,
        score_chunk_size: int | None = None,
    ) -> None:
        """Initialize the BoTorch acquisition base.

        Parameters
        ----------
        maximize : bool, default=True
            If True, the acquisition assumes a maximization objective.
        target_fidelity_value : float, optional
            Encoded fidelity level at which the objective is ultimately
            evaluated. In multi-fidelity settings, acquisition functions
            measure the value of lower-fidelity queries in terms of their
            impact on a designated *target fidelity* — typically the highest
            fidelity, but not restricted to it. If ``None``, the target
            fidelity is inferred from the surrogate.
        project_to_target_fidelity_fn : callable, optional
            Callable that maps encoded inputs to the target fidelity level.
            Given an encoded input tensor, returns a version where the
            fidelity dimension has been set or transformed to the target
            fidelity. In the common case this corresponds to setting the
            fidelity coordinate to a fixed value (e.g. the highest fidelity),
            but more general transformations are supported. If ``None``, a
            default projection is constructed from the surrogate.
        score_chunk_size : int, optional
            Maximum number of singleton candidates to encode and score at
            once. ``None`` keeps scoring unbounded.
        """
        if score_chunk_size is not None and score_chunk_size <= 0:
            raise ValueError("score_chunk_size must be positive when provided.")

        super().__init__()
        self.maximize = maximize
        self._score_chunk_size = score_chunk_size

        # User-specified multi-fidelity configuration
        self._target_fidelity_value_override = target_fidelity_value
        self._project_to_target_fidelity_fn_override = project_to_target_fidelity_fn

        # Typed runtime state populated during update()
        self._botorch_surrogate: Optional[BoTorchGPSurrogate] = None
        self._observations_cache: Optional[list[Observation]] = None
        self._botorch_acqf: Optional[Any] = None

        # Resolved helpers populated during update()
        self._resolved_target_fidelity_value: Optional[float] = None
        self._resolved_project_to_target_fidelity_fn: Optional[
            Callable[[torch.Tensor], torch.Tensor]
        ] = None

    def update(
        self,
        surrogate: Surrogate,
        observations: Optional[Iterable[Observation]] = None,
    ) -> None:
        """Refresh the acquisition state after the surrogate has been updated.

        This method validates and stores a typed BoTorch surrogate, processes
        observations when provided, resolves shared multi-fidelity helpers, and
        rebuilds the internal BoTorch acquisition object.

        Parameters
        ----------
        surrogate : Surrogate
            Surrogate model to use for subsequent acquisition scoring. Must be a
            ``BoTorchGPSurrogate``.
        observations : Optional[Iterable[Observation]]
            Optional iterable of current observations.

        Raises
        ------
        TypeError
            If the surrogate is not a ``BoTorchGPSurrogate``.

        Warns
        -----
        UserWarning
            If a multi-fidelity surrogate is paired with a non-multi-fidelity
            acquisition function.
        """
        if not isinstance(surrogate, BoTorchGPSurrogate):
            raise TypeError(
                f"{self.__class__.__name__} requires a BoTorchGPSurrogate, "
                f"but received {type(surrogate).__name__}."
            )
        if surrogate.is_multi_fidelity and not self._supports_multi_fidelity:
            warnings.warn(
                f"{type(self).__name__} is not a multi-fidelity acquisition function "
                "and will not account for fidelity costs or structure. "
                "Acquisition scores may not reflect the true cost-adjusted value "
                "of querying at lower fidelities.",
                UserWarning,
                stacklevel=2,
            )
        obs_list = list(observations) if observations is not None else None
        super().update(surrogate, obs_list)

        self._botorch_surrogate = surrogate
        self._observations_cache = obs_list

        # Resolve shared multi-fidelity helpers before building the acqf.
        self._resolved_target_fidelity_value = self._resolve_target_fidelity_value()
        self._resolved_project_to_target_fidelity_fn = (
            self._resolve_projection_to_target_fidelity()
        )

        self._botorch_acqf = self._build_botorch_acquisition()

    def _require_botorch_acqf(self) -> Any:
        """Return the internal BoTorch acquisition object.

        Returns
        -------
        result : Any
            The internal BoTorch acquisition object.

        Raises
        ------
        RuntimeError
            If ``update()`` has not yet been called successfully.
        """
        if self._botorch_acqf is None:
            raise RuntimeError(
                f"{self.__class__.__name__} has no BoTorch acquisition object yet. "
                "Call update() after fitting the surrogate before scoring."
            )
        return self._botorch_acqf

    def _resolve_target_fidelity_value(self) -> Optional[float]:
        """Resolve the encoded target fidelity value.

        Resolution order:
        1. User-provided override.
        2. Surrogate-provided default.

        Returns
        -------
        result : Optional[float]
            Encoded target fidelity value, or ``None`` if not applicable.
        """
        if self._target_fidelity_value_override is not None:
            return self._target_fidelity_value_override

        if self._botorch_surrogate is None:
            return None

        if isinstance(self._botorch_surrogate, TargetFidelityProjector):
            return self._botorch_surrogate.get_target_fidelity_value()
        return None

    def _resolve_projection_to_target_fidelity(
        self,
    ) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
        """Resolve the projection callable used for target-fidelity projection.

        Resolution order:
        1. User-provided projection callable.
        2. Default projection built from surrogate fidelity metadata.

        Returns
        -------
        result : Optional[Callable[[torch.Tensor], torch.Tensor]]
            Projection callable, or ``None`` if not applicable.

        Raises
        ------
        RuntimeError
            If projection is requested in multi-fidelity mode but required
            fidelity metadata is unavailable.
        """
        if self._botorch_surrogate is None:
            return None
        if not self._botorch_surrogate.is_multi_fidelity:
            return None

        if self._project_to_target_fidelity_fn_override is not None:
            return self._project_to_target_fidelity_fn_override

        if not isinstance(self._botorch_surrogate, TargetFidelityProjector):
            raise RuntimeError(
                "Multi-fidelity target projection requires a "
                "TargetFidelityProjector surrogate."
            )

        fidelity_dim = self._botorch_surrogate.get_fidelity_dimension()
        target_value = self._resolved_target_fidelity_value

        if fidelity_dim is None:
            raise RuntimeError(
                "Multi-fidelity surrogate reported no fidelity dimension."
            )
        if target_value is None:
            raise RuntimeError(
                "Could not resolve a target fidelity value for multi-fidelity acquisition."
            )

        def project_to_target_fidelity(X: torch.Tensor) -> torch.Tensor:
            """Project encoded model-space inputs to the target fidelity.

            Parameters
            ----------
            X : torch.Tensor
                Encoded model-space input tensor whose last dimension is the
                feature dimension.

            Returns
            -------
            result : torch.Tensor
                Copy of ``X`` with the fidelity dimension set to the target value.
            """
            X_projected = X.clone()
            X_projected[..., fidelity_dim] = target_value
            return X_projected

        return project_to_target_fidelity

    @abstractmethod
    def _build_botorch_acquisition(self) -> Any:
        """Construct and return the internal BoTorch acquisition object.

        Returns
        -------
        result : Any
            Concrete BoTorch acquisition object built from the current surrogate
            state, observations cache, and any resolved multi-fidelity helpers.
        """
        pass

    def _resolve_best_f(self, best_f_override: Optional[float] = None) -> float:
        """Resolve the best observed objective value for improvement-based acquisitions.

        Resolution order:
        1. User-provided override.
        2. Computed from cached observations (max if maximize, min otherwise).
        3. Computed from surrogate training targets as fallback.

        Parameters
        ----------
        best_f_override : float, optional
            User-provided best objective value.

        Returns
        -------
        result : float
            Best observed objective value.

        Raises
        ------
        RuntimeError
            If no observations or training data are available.
        """
        if best_f_override is not None:
            return best_f_override

        if self._observations_cache is not None and len(self._observations_cache) > 0:
            ys = [float(obs.y) for obs in self._observations_cache]
            return max(ys) if self.maximize else min(ys)

        if self._botorch_surrogate is not None:
            _, train_Y = self._botorch_surrogate.get_train_data()
            if train_Y.dim() > 1 and train_Y.shape[-1] > 1:
                raise RuntimeError(
                    "Cannot auto-resolve best_f for a multi-output surrogate. "
                    "Pass best_f explicitly."
                )
            return train_Y.max().item() if self.maximize else train_Y.min().item()

        raise RuntimeError(
            "Cannot resolve best_f: no observations or training data available. "
            "Call update() with observations or provide best_f explicitly."
        )

    def _score_encoded(self, X: torch.Tensor) -> list[float]:
        """Evaluate the BoTorch acquisition on an already-encoded tensor.

        Parameters
        ----------
        X : torch.Tensor
            Encoded input tensor ready for the BoTorch acquisition function.

        Returns
        -------
        result : list[float]
            Acquisition scores in input order.
        """
        botorch_acqf = self._require_botorch_acqf()
        with torch.no_grad():
            values = botorch_acqf(X)
        return values.detach().cpu().reshape(-1).tolist()

    def score(
        self,
        candidates: Iterable[Candidate],
        cost_weighting: Optional[
            Callable[[list[float], list[Candidate]], list[float]]
        ] = None,
    ) -> list[float]:
        """Score candidates by evaluating them against the acquisition function.

        Returns a constant score of ``1.0`` for every candidate when the
        acquisition has not yet been coupled to a fitted surrogate. This
        allows the active learning loop to sample candidates uniformly on
        the first round before any observations are available.

        When ``score_chunk_size`` is configured, fitted acquisitions encode
        and score at most that many singleton candidates at a time. The
        default ``None`` preserves unbounded scoring.

        Parameters
        ----------
        candidates : Iterable[Candidate]
            Iterable of candidates to score.
        cost_weighting : callable, optional
            If provided, called as ``cost_weighting(raw_scores, candidates)``
            after scoring and its return value is used in place of the raw
            scores. Not applied before ``update()`` has been called.
        Returns
        -------
        result : list[float]
            Acquisition scores in the same order as the input candidates.
            All ``1.0`` when called before ``update()``.
        """
        cand_list = list(candidates)
        if not cand_list:
            return []
        if self._botorch_acqf is None:
            return [1.0] * len(cand_list)

        if self._score_chunk_size is None:
            X = self._botorch_surrogate.encode_candidates(cand_list).unsqueeze(1)  # type: ignore[union-attr]
            raw_scores = self._score_encoded(X)
        else:
            raw_scores = []
            for start in range(0, len(cand_list), self._score_chunk_size):
                chunk = cand_list[start : start + self._score_chunk_size]
                X = self._botorch_surrogate.encode_candidates(chunk).unsqueeze(1)  # type: ignore[union-attr]
                raw_scores.extend(self._score_encoded(X))
                del X

        if cost_weighting is None:
            return raw_scores
        return cost_weighting(raw_scores, cand_list)

    def predicted_value(self, candidates: Iterable[Candidate]) -> list[float]:
        """Return each candidate's posterior mean under the fitted surrogate.

        The acquisition score says how informative a candidate is, which for an
        entropy acquisition is not monotone in the predicted objective, so it
        cannot be used to band candidates by predicted value.
        :class:`~activelearning.selector.diverse_stratified_selector.DiverseStratifiedSelector`
        bands by this instead. The value is the posterior mean on the model's
        own output scale, whatever ``maximize`` is, so band edges for a
        minimized objective are on that scale too.

        Candidates are encoded and evaluated in ``score_chunk_size`` chunks
        when one is configured, matching :meth:`score`.

        Parameters
        ----------
        candidates : Iterable[Candidate]
            Candidates to predict.

        Returns
        -------
        result : list[float]
            Posterior means in the order of the input candidates.

        Raises
        ------
        RuntimeError
            If the acquisition has no surrogate yet, so there is nothing to
            predict with.
        """
        cand_list = list(candidates)
        if not cand_list:
            return []
        if self._botorch_surrogate is None:
            raise RuntimeError(
                f"{type(self).__name__} has no surrogate yet, so it cannot predict a value "
                "to band by. Call update() after fitting the surrogate."
            )
        model = self._botorch_surrogate.get_model()
        model.eval()
        size = self._score_chunk_size or len(cand_list)
        means: list[float] = []
        for start in range(0, len(cand_list), size):
            chunk = cand_list[start : start + size]
            X = self._botorch_surrogate.encode_candidates(chunk)
            with torch.no_grad():
                mean = model.posterior(X).mean
            means.extend(mean.detach().cpu().reshape(-1).tolist())
            del X, mean
        if len(means) != len(cand_list):
            raise RuntimeError(
                f"{type(self).__name__} predicted {len(means)} value(s) for "
                f"{len(cand_list)} candidate(s); the surrogate is not single-output."
            )
        return means

    def score_encoded(
        self,
        features: torch.Tensor,
        *,
        chunk_size: Optional[int] = None,
    ) -> list[float]:
        """Score rows that are already in model space, without re-encoding them.

        :meth:`score` encodes each chunk of candidates on every call. When the
        surrogate's encoder is backed by a persistent feature cache keyed by an
        ordered prefix of its inputs, a chunk is not such a prefix, so chunked
        scoring misses the cache and silently falls back to live encoding. This
        takes the encoded matrix directly, leaving the caller to encode each
        evaluation set once.

        Parameters
        ----------
        features : torch.Tensor
            Model-space rows shaped ``(n, d)``, as returned by the surrogate's
            ``encode_candidates``. Each row is scored as a q-batch of one.
            May live on another device or dtype than the surrogate; each
            chunk is moved to the surrogate's before it is scored.
        chunk_size : int, optional
            Rows per acquisition call. ``None`` scores them all at once.

        Returns
        -------
        list[float]
            One score per row, in input order. All ``1.0`` when called before
            ``update()``, matching :meth:`score`.

        Raises
        ------
        ValueError
            If ``features`` is not two-dimensional, or ``chunk_size`` is not
            positive.
        """
        if features.ndim != 2:
            raise ValueError(
                f"features must be two-dimensional (n, d), got {tuple(features.shape)}."
            )
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        rows = features.shape[0]
        if rows == 0:
            return []
        if self._botorch_acqf is None:
            return [1.0] * rows

        step = chunk_size or rows
        surrogate = self._botorch_surrogate
        scores: list[float] = []
        for start in range(0, rows, step):
            # Moved one chunk at a time, so a set held on the CPU never has to
            # fit on the model's device whole.
            X = features[start : start + step].unsqueeze(1)
            if surrogate is not None:
                X = X.to(device=surrogate.device, dtype=surrogate.dtype)
            scores.extend(self._score_encoded(X))
            del X
        return scores


class AnalyticBoTorchAcquisition(BoTorchAcquisitionBase):
    """Intermediate base class for analytic BoTorch acquisition functions.

    Analytic acquisition functions support singleton scoring where each candidate
    is evaluated independently. Examples include UCB, EI, PI, and posterior mean.

    Notes
    -----
    Analytic BoTorch acquisition functions operate on independently scored
    candidates. This class implements ``score()`` and does not support batch
    joint scoring (see ``QBatchBoTorchAcquisition`` for batch support).
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the analytic BoTorch acquisition.

        Parameters
        ----------
        **kwargs
            Forwarded to ``BoTorchAcquisitionBase.__init__``.
        """
        super().__init__(**kwargs)


class QBatchBoTorchAcquisition(BoTorchAcquisitionBase):
    """Intermediate base class for q-batch / Monte Carlo BoTorch acquisitions.

    This class implements singleton scoring for BoTorch acquisition functions
    that operate on q-batches. Each candidate is evaluated independently as a
    q-batch of size 1.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the q-batch BoTorch acquisition.

        Parameters
        ----------
        **kwargs
            Forwarded to ``BoTorchAcquisitionBase.__init__``.
        """
        super().__init__(**kwargs)
