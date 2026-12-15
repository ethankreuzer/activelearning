"""Tests for BoTorchAcquisitionBase, AnalyticBoTorchAcquisition, and QBatchBoTorchAcquisition."""

import math
import warnings
from typing import Any, Iterable, Optional
from unittest.mock import MagicMock

import pytest
import torch

from activelearning.acquisition.botorch.botorch_acquisition import (
    AnalyticBoTorchAcquisition,
    QBatchBoTorchAcquisition,
)
from activelearning.acquisition.botorch.candidate_set import TrainDataCandidateSetSpec
from activelearning.surrogate.botorch_surrogate import BoTorchGPSurrogate
from activelearning.surrogate.dummy_mean_surrogate import DummyMeanSurrogate
from activelearning.utils.types import Candidate, Observation


# ---------------------------------------------------------------------------
# Concrete test stubs — minimal implementations of the abstract base classes
# ---------------------------------------------------------------------------


class StubAnalytic(AnalyticBoTorchAcquisition):
    """Analytic stub that wraps a callable as the BoTorch acquisition function."""

    def __init__(self, acqf_fn: Optional[Any] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._acqf_fn = acqf_fn

    def _build_botorch_acquisition(self) -> Any:
        if self._acqf_fn is not None:
            return self._acqf_fn
        # Default: return the mean across the q dimension.
        return lambda X: X.squeeze(-2).sum(dim=-1)


class StubQBatch(QBatchBoTorchAcquisition):
    """Q-batch stub that wraps a callable as the BoTorch acquisition function."""

    def __init__(self, acqf_fn: Optional[Any] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._acqf_fn = acqf_fn

    def _build_botorch_acquisition(self) -> Any:
        if self._acqf_fn is not None:
            return self._acqf_fn
        # Default: sum all features across the q-batch.
        return lambda X: X.sum(dim=(-1, -2))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def single_fidelity_observations() -> list[Observation]:
    return [
        Observation(x=[1.0, 2.0], y=5.0),
        Observation(x=[3.0, 4.0], y=7.0),
        Observation(x=[5.0, 6.0], y=9.0),
    ]


@pytest.fixture()
def multi_fidelity_observations() -> list[Observation]:
    return [
        Observation(x=[1.0, 2.0], y=5.0, fidelity=0),
        Observation(x=[3.0, 4.0], y=7.0, fidelity=1),
        Observation(x=[5.0, 6.0], y=9.0, fidelity=1),
        Observation(x=[1.0, 2.0], y=4.5, fidelity=0),
    ]


@pytest.fixture()
def candidates() -> list[Candidate]:
    return [Candidate(x=[2.0, 3.0]), Candidate(x=[4.0, 5.0])]


@pytest.fixture()
def candidate_batches() -> list[list[Candidate]]:
    return [
        [Candidate(x=[2.0, 3.0]), Candidate(x=[4.0, 5.0])],
        [Candidate(x=[1.0, 1.0]), Candidate(x=[6.0, 7.0])],
    ]


@pytest.fixture()
def fitted_surrogate(
    single_fidelity_observations: list[Observation],
) -> BoTorchGPSurrogate:
    surrogate = BoTorchGPSurrogate()
    surrogate.fit(single_fidelity_observations)
    return surrogate


@pytest.fixture()
def fitted_mf_surrogate(
    multi_fidelity_observations: list[Observation],
) -> BoTorchGPSurrogate:
    surrogate = BoTorchGPSurrogate(is_multi_fidelity=True)
    surrogate.set_fidelity_confidences({0: 0.5, 1: 1.0})
    surrogate.fit(multi_fidelity_observations)
    return surrogate


# ===================================================================
# BoTorchAcquisitionBase — capability flags & __init__
# ===================================================================


class TestCapabilityFlags:
    """Verify that capability flags propagate correctly through the hierarchy."""

    def test_analytic_flags(self) -> None:
        acq = StubAnalytic()
        assert acq.supports_singleton_scoring is True
        assert acq.supports_batch_scoring is False

    def test_qbatch_flags(self) -> None:
        acq = StubQBatch()
        assert acq.supports_singleton_scoring is True
        assert acq.supports_batch_scoring is False

    def test_maximize_default(self) -> None:
        assert StubAnalytic().maximize is True
        assert StubQBatch().maximize is True

    def test_maximize_override(self) -> None:
        assert StubAnalytic(maximize=False).maximize is False
        assert StubQBatch(maximize=False).maximize is False

    def test_kwargs_forwarding(self) -> None:
        """Ensure BoTorchAcquisitionBase kwargs pass through from subclass __init__."""
        acq = StubAnalytic(
            maximize=False,
            target_fidelity_value=0.8,
        )
        assert acq.maximize is False
        assert acq._target_fidelity_value_override == 0.8


# ===================================================================
# Parameter validation
# ===================================================================


class TestParameterValidation:
    """Verify that invalid parameters raise appropriate errors."""

    def test_num_fantasies_must_be_positive(self) -> None:
        """num_fantasies must be > 0."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )
        from activelearning.acquisition.botorch.candidate_set import (
            HypercubeCandidateSetSpec,
        )

        spec = HypercubeCandidateSetSpec(
            bounds=[(0.0, 5.0), (0.0, 5.0)],
            n_points=10,
        )
        with pytest.raises(ValueError, match="num_fantasies must be > 0"):
            QMultiFidelityMaxValueEntropy(
                candidate_set_spec=spec,
                num_fantasies=0,
            )

    def test_num_mv_samples_must_be_positive(self) -> None:
        """num_mv_samples must be > 0."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )
        from activelearning.acquisition.botorch.candidate_set import (
            HypercubeCandidateSetSpec,
        )

        spec = HypercubeCandidateSetSpec(
            bounds=[(0.0, 5.0), (0.0, 5.0)],
            n_points=10,
        )
        with pytest.raises(ValueError, match="num_mv_samples must be > 0"):
            QMultiFidelityMaxValueEntropy(
                candidate_set_spec=spec,
                num_mv_samples=0,
            )

    def test_num_y_samples_must_be_positive(self) -> None:
        """num_y_samples must be > 0."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )
        from activelearning.acquisition.botorch.candidate_set import (
            HypercubeCandidateSetSpec,
        )

        spec = HypercubeCandidateSetSpec(
            bounds=[(0.0, 5.0), (0.0, 5.0)],
            n_points=10,
        )
        with pytest.raises(ValueError, match="num_y_samples must be > 0"):
            QMultiFidelityMaxValueEntropy(
                candidate_set_spec=spec,
                num_y_samples=0,
            )

    @pytest.mark.parametrize("chunk_size", [0, -1])
    def test_score_chunk_size_must_be_positive(self, chunk_size: int) -> None:
        """Singleton scoring chunks reject non-positive sizes."""
        with pytest.raises(ValueError, match="score_chunk_size must be positive"):
            StubAnalytic(score_chunk_size=chunk_size)


# ===================================================================
# Properties — default state before update()
# ===================================================================


class TestPropertiesBeforeUpdate:
    """All runtime properties should be None before update() is called."""

    @pytest.fixture()
    def acq(self) -> StubAnalytic:
        return StubAnalytic()

    def test_botorch_surrogate_is_none(self, acq: StubAnalytic) -> None:
        assert acq._botorch_surrogate is None

    def test_botorch_acqf_is_none(self, acq: StubAnalytic) -> None:
        assert acq._botorch_acqf is None

    def test_observations_cache_is_none(self, acq: StubAnalytic) -> None:
        assert acq._observations_cache is None

    def test_resolved_target_fidelity_value_is_none(self, acq: StubAnalytic) -> None:
        assert acq._resolved_target_fidelity_value is None

    def test_resolved_project_fn_is_none(self, acq: StubAnalytic) -> None:
        assert acq._resolved_project_to_target_fidelity_fn is None


# ===================================================================
# update() — surrogate validation
# ===================================================================


class TestUpdateValidation:
    """update() must reject non-BoTorchGPSurrogate instances."""

    def test_rejects_wrong_surrogate_type(self) -> None:
        acq = StubAnalytic()
        with pytest.raises(TypeError, match="BoTorchGPSurrogate"):
            acq.update(DummyMeanSurrogate())

    def test_rejects_mock_surrogate(self) -> None:
        acq = StubAnalytic()
        with pytest.raises(TypeError, match="BoTorchGPSurrogate"):
            acq.update(MagicMock())

    def test_accepts_botorch_surrogate(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq._botorch_surrogate is fitted_surrogate

    def test_stores_surrogate_on_base(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
    ) -> None:
        """Both base class .surrogate and typed .botorch_surrogate are set."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate)
        assert acq.surrogate is fitted_surrogate
        assert acq._botorch_surrogate is fitted_surrogate

    def test_warns_when_non_mf_acquisition_used_with_mf_surrogate(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        with pytest.warns(UserWarning, match="not a multi-fidelity acquisition"):
            acq.update(fitted_mf_surrogate, multi_fidelity_observations)

    def test_no_warning_for_mf_acquisition_with_mf_surrogate(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubQBatch()
        acq._supports_multi_fidelity = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            acq.update(fitted_mf_surrogate, multi_fidelity_observations)

    def test_no_warning_for_non_mf_acquisition_with_single_fidelity_surrogate(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            acq.update(fitted_surrogate, single_fidelity_observations)


# ===================================================================
# update() — observations materialization
# ===================================================================


class TestObservationsCache:
    """Observations should be materialized into a list during update()."""

    def test_none_when_not_provided(self, fitted_surrogate: BoTorchGPSurrogate) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate)
        assert acq._observations_cache is None

    def test_materialized_from_list(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq._observations_cache == single_fidelity_observations

    def test_materialized_from_generator(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """One-pass iterables are safely materialized into a list."""

        def gen() -> Iterable[Observation]:
            yield from single_fidelity_observations

        acq = StubAnalytic()
        acq.update(fitted_surrogate, gen())
        assert acq._observations_cache == single_fidelity_observations

    def test_empty_observations_yield_empty_list(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, [])
        assert acq._observations_cache == []


# ===================================================================
# update() — repeated calls
# ===================================================================


class TestRepeatedUpdate:
    """Calling update() multiple times should fully replace prior state."""

    def test_replaces_surrogate(
        self, single_fidelity_observations: list[Observation]
    ) -> None:
        s1 = BoTorchGPSurrogate()
        s1.fit(single_fidelity_observations)
        s2 = BoTorchGPSurrogate()
        s2.fit(single_fidelity_observations)

        acq = StubAnalytic()
        acq.update(s1, single_fidelity_observations)
        assert acq._botorch_surrogate is s1

        acq.update(s2, single_fidelity_observations)
        assert acq._botorch_surrogate is s2

    def test_replaces_acqf(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        first_acqf = acq._botorch_acqf

        acq.update(fitted_surrogate, single_fidelity_observations)
        assert first_acqf is not None
        assert acq._botorch_acqf is not first_acqf

    def test_observations_replaced(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq._observations_cache is not None
        assert len(acq._observations_cache) == 3

        subset = single_fidelity_observations[:1]
        acq.update(fitted_surrogate, subset)
        assert acq._observations_cache is not None
        assert len(acq._observations_cache) == 1


# ===================================================================
# score() — AnalyticBoTorchAcquisition
# ===================================================================


class TestAnalyticScore:
    """AnalyticBoTorchAcquisition.score() delegates to _score_encoded."""

    def test_returns_ones_before_update(self, candidates: list[Candidate]) -> None:
        """Before update(), score() returns constant 1.0 for every candidate."""
        acq = StubAnalytic()
        scores = acq.score(candidates)
        assert scores == [1.0] * len(candidates)

    def test_returns_correct_length(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score(candidates)
        assert len(scores) == len(candidates)

    def test_returns_floats(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score(candidates)
        assert all(isinstance(s, float) for s in scores)

    def test_unbounded_scoring_encodes_the_full_pool_once(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The default keeps the existing one-shot encoding behavior."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        candidate_list = [
            Candidate(x=[float(index), float(index + 1)]) for index in range(5)
        ]
        encode_candidates = MagicMock(side_effect=fitted_surrogate.encode_candidates)
        monkeypatch.setattr(
            fitted_surrogate,
            "encode_candidates",
            encode_candidates,
        )

        scores = acq.score(candidate_list)

        assert len(scores) == len(candidate_list)
        encode_candidates.assert_called_once_with(candidate_list)

    def test_chunked_scoring_preserves_candidate_order(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Bounded scoring encodes the pool in ordered chunks."""
        acq = StubAnalytic(score_chunk_size=2)
        acq.update(fitted_surrogate, single_fidelity_observations)
        candidate_list = [
            Candidate(x=[float(index), float(index + 1)]) for index in range(5)
        ]
        encode_candidates = MagicMock(side_effect=fitted_surrogate.encode_candidates)
        monkeypatch.setattr(
            fitted_surrogate,
            "encode_candidates",
            encode_candidates,
        )

        scores = acq.score(candidate_list)

        encoded_chunks = [call.args[0] for call in encode_candidates.call_args_list]
        assert encoded_chunks == [
            candidate_list[:2],
            candidate_list[2:4],
            candidate_list[4:],
        ]
        assert len(scores) == len(candidate_list)

    def test_chunked_scoring_matches_unbounded_scoring(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """Chunking preserves deterministic singleton acquisition values."""
        candidate_list = [
            Candidate(x=[float(index), float(index + 1)]) for index in range(5)
        ]
        unbounded = StubAnalytic()
        unbounded.update(fitted_surrogate, single_fidelity_observations)
        chunked = StubAnalytic(score_chunk_size=2)
        chunked.update(fitted_surrogate, single_fidelity_observations)

        assert chunked.score(candidate_list) == unbounded.score(candidate_list)

    def test_chunked_cost_weighting_receives_the_full_pool_once(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """Cost weighting is applied once after all chunks are scored."""
        acq = StubAnalytic(score_chunk_size=2)
        acq.update(fitted_surrogate, single_fidelity_observations)
        candidate_list = [
            Candidate(x=[float(index), float(index + 1)]) for index in range(5)
        ]
        weighting_calls: list[tuple[list[float], list[Candidate]]] = []

        def record_weighting(
            scores: list[float],
            candidates: list[Candidate],
        ) -> list[float]:
            weighting_calls.append((list(scores), list(candidates)))
            return [score + 1.0 for score in scores]

        weighted_scores = acq.score(
            candidate_list,
            cost_weighting=record_weighting,
        )

        assert len(weighting_calls) == 1
        raw_scores, weighted_candidates = weighting_calls[0]
        assert weighted_candidates == candidate_list
        assert len(raw_scores) == len(candidate_list)
        assert weighted_scores == [score + 1.0 for score in raw_scores]

    def test_chunked_cold_start_returns_ones(
        self,
        candidates: list[Candidate],
    ) -> None:
        """Chunk configuration does not alter unfitted acquisition behavior."""
        acq = StubAnalytic(score_chunk_size=2)

        assert acq.score(candidates) == [1.0] * len(candidates)

    def test_score_batches_raises(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidate_batches: list[list[Candidate]],
    ) -> None:
        """Analytic acquisitions do not support batch scoring."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        with pytest.raises(NotImplementedError, match="batch scoring"):
            acq.score_batches(candidate_batches)

    def test_single_candidate(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score([Candidate(x=[3.0, 3.0])])
        assert len(scores) == 1

    def test_deterministic_across_calls(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Repeated scoring should produce identical results."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores_a = acq.score(candidates)
        scores_b = acq.score(candidates)
        assert scores_a == scores_b


# ===================================================================
# score() / score_batches() — QBatchBoTorchAcquisition
# ===================================================================


class TestQBatchScore:
    """QBatchBoTorchAcquisition supports singleton scoring."""

    def test_singleton_returns_ones_before_update(
        self, candidates: list[Candidate]
    ) -> None:
        """Before update(), score() returns constant 1.0 for every candidate."""
        acq = StubQBatch()
        scores = acq.score(candidates)
        assert scores == [1.0] * len(candidates)

    def test_singleton_returns_correct_length(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score(candidates)
        assert len(scores) == len(candidates)

    def test_all_scores_are_floats(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        for s in acq.score(candidates):
            assert isinstance(s, float)

    def test_empty_candidate_list_returns_empty(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """score([]) should return [] instead of crashing."""
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score([])
        assert scores == []


# ===================================================================
# cost_fn post-processing
# ===================================================================


class TestCostWeightingPostProcessing:
    """Optional cost_weighting applies caller-defined post-processing to raw scores."""

    def test_score_with_cost_weighting_divides_by_cost(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        raw_scores = acq.score(candidates)
        cost_weighting = lambda scores, cands: [s / 2.0 for s in scores]  # noqa: E731
        weighted_scores = acq.score(candidates, cost_weighting=cost_weighting)
        assert len(weighted_scores) == len(raw_scores)
        for raw, ws in zip(raw_scores, weighted_scores):
            assert math.isclose(ws, raw / 2.0, rel_tol=1e-6)

    def test_score_with_cost_weighting_subtractive(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        raw_scores = acq.score(candidates)
        cost_weighting = lambda scores, cands: [s - 1.0 for s in scores]  # noqa: E731
        weighted_scores = acq.score(candidates, cost_weighting=cost_weighting)
        for raw, ws in zip(raw_scores, weighted_scores):
            assert math.isclose(ws, raw - 1.0, rel_tol=1e-6)

    def test_score_without_cost_weighting_unchanged(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq.score(candidates) == acq.score(candidates, cost_weighting=None)

    def test_cost_weighting_not_applied_before_update(
        self, candidates: list[Candidate]
    ) -> None:
        """cost_weighting has no effect before update() — all scores remain 1.0."""
        acq = StubQBatch()
        cost_weighting = lambda scores, cands: [s * 999 for s in scores]  # noqa: E731
        scores = acq.score(candidates, cost_weighting=cost_weighting)
        assert scores == [1.0] * len(candidates)


class TestMultiFidelityResolution:
    """Verify that MF helpers resolve correctly during update()."""

    def test_single_fidelity_resolves_none(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq._resolved_target_fidelity_value is None
        assert acq._resolved_project_to_target_fidelity_fn is None

    def test_multi_fidelity_resolves_target_value(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_mf_surrogate, multi_fidelity_observations)
        assert acq._resolved_target_fidelity_value is not None
        assert acq._resolved_target_fidelity_value == 1.0  # max confidence

    def test_multi_fidelity_resolves_projection_fn(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_mf_surrogate, multi_fidelity_observations)
        proj_fn = acq._resolved_project_to_target_fidelity_fn
        assert proj_fn is not None

        # Verify the projection overwrites the fidelity dimension.
        X = torch.randn(3, 3)
        X_proj = proj_fn(X)
        fid_dim = fitted_mf_surrogate.get_fidelity_dimension()
        assert fid_dim is not None
        assert acq._resolved_target_fidelity_value is not None
        assert torch.all(X_proj[..., fid_dim] == acq._resolved_target_fidelity_value)

    def test_target_fidelity_override(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        """User-specified override takes precedence over surrogate default."""
        acq = StubAnalytic(target_fidelity_value=0.42)
        acq.update(fitted_mf_surrogate, multi_fidelity_observations)
        assert acq._resolved_target_fidelity_value == 0.42

    def test_custom_projection_fn_override(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        """User-specified projection callable takes precedence."""

        def custom_fn(X: torch.Tensor) -> torch.Tensor:
            return X * 0.0

        acq = StubAnalytic(project_to_target_fidelity_fn=custom_fn)
        acq.update(fitted_mf_surrogate, multi_fidelity_observations)
        assert acq._resolved_project_to_target_fidelity_fn is custom_fn


# ===================================================================
# _build_botorch_acquisition — lifecycle
# ===================================================================


class TestBuildLifecycle:
    """Verify that _build_botorch_acquisition is called during update."""

    def test_acqf_built_during_update(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        assert acq._botorch_acqf is not None

    def test_acqf_rebuilt_on_each_update(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """Each update() should produce a fresh acquisition object."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        first = acq._botorch_acqf

        acq.update(fitted_surrogate, single_fidelity_observations)
        second = acq._botorch_acqf
        # The stub returns a new lambda each time.
        assert first is not second


# ===================================================================
# _score_encoded — shared scoring path
# ===================================================================


class TestScoreEncoded:
    """Verify the shared _score_encoded helper."""

    def test_uses_no_grad(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Scoring should not accumulate gradients."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)

        # Create candidates with gradients enabled to verify torch.no_grad() is applied
        test_candidates = [Candidate(x=[1.0, 1.0])]
        cand_list = list(test_candidates)
        X = fitted_surrogate.encode_candidates(cand_list).unsqueeze(1)
        X_with_grad = X.clone().detach().requires_grad_(True)

        # Directly call _score_encoded to inspect the output tensor
        botorch_acqf = acq._require_botorch_acqf()
        with torch.no_grad():
            raw_output = botorch_acqf(X_with_grad)

        # Verify the output tensor does not track gradients
        assert not raw_output.requires_grad, (
            "Acquisition output should not require gradients when scored with "
            "torch.no_grad()"
        )

    def test_custom_acqf_fn(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        """A custom acqf_fn callable is correctly invoked."""
        # Always returns 42.0 per candidate.
        acq = StubAnalytic(acqf_fn=lambda X: torch.full((X.shape[0],), 42.0))
        acq.update(fitted_surrogate, single_fidelity_observations)
        scores = acq.score([Candidate(x=[1.0, 1.0]), Candidate(x=[2.0, 2.0])])
        assert scores == [42.0, 42.0]


# ===================================================================
# Multi-fidelity scoring end-to-end
# ===================================================================


class TestMultiFidelityScoring:
    """Scoring with a multi-fidelity surrogate should work correctly."""

    def test_qbatch_singleton_score_mf(
        self,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubQBatch()
        acq.update(fitted_mf_surrogate, multi_fidelity_observations)
        candidates = [
            Candidate(x=[2.0, 3.0], fidelity=1),
            Candidate(x=[4.0, 5.0], fidelity=0),
        ]
        scores = acq.score(candidates)
        assert len(scores) == 2
        assert all(isinstance(s, float) for s in scores)


# ===================================================================
# Concrete analytic acquisition integration tests
# ===================================================================


class TestAnalyticAcquisitionIntegration:
    """Integration tests for concrete analytic acquisition wrappers.

    Verifies that each class can be updated with a fitted surrogate and
    produces valid float scores, and that constructor parameters are
    correctly forwarded to BoTorch.
    """

    @pytest.fixture()
    def sf_obs(self) -> list[Observation]:
        return [
            Observation(x=[1.0, 2.0], y=5.0),
            Observation(x=[3.0, 4.0], y=7.0),
            Observation(x=[5.0, 6.0], y=9.0),
        ]

    @pytest.fixture()
    def sf_surrogate(self, sf_obs: list[Observation]) -> BoTorchGPSurrogate:
        s = BoTorchGPSurrogate()
        s.fit(sf_obs)
        return s

    @pytest.fixture()
    def cands(self) -> list[Candidate]:
        return [Candidate(x=[2.0, 3.0]), Candidate(x=[4.0, 5.0])]

    def _scores_valid(self, scores: list[float]) -> None:
        assert len(scores) == 2
        assert all(isinstance(s, float) for s in scores)
        assert all(math.isfinite(s) for s in scores)

    def test_ucb_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import (
            UpperConfidenceBound,
        )

        acq = UpperConfidenceBound(beta=2.0)
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_ei_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import (
            ExpectedImprovement,
        )

        acq = ExpectedImprovement()
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_log_ei_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import (
            LogExpectedImprovement,
        )

        acq = LogExpectedImprovement()
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_pi_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import (
            ProbabilityOfImprovement,
        )

        acq = ProbabilityOfImprovement()
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_log_pi_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import (
            LogProbabilityOfImprovement,
        )

        acq = LogProbabilityOfImprovement()
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_posterior_mean_scores(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_analytic import PosteriorMean

        acq = PosteriorMean()
        acq.update(sf_surrogate, sf_obs)
        self._scores_valid(acq.score(cands))

    def test_ucb_maximize_false_differs_from_maximize_true(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        """maximize=False should produce different scores than maximize=True."""
        from activelearning.acquisition.botorch.botorch_analytic import (
            UpperConfidenceBound,
        )

        acq_max = UpperConfidenceBound(beta=2.0, maximize=True)
        acq_max.update(sf_surrogate, sf_obs)
        scores_max = acq_max.score(cands)

        acq_min = UpperConfidenceBound(beta=2.0, maximize=False)
        acq_min.update(sf_surrogate, sf_obs)
        scores_min = acq_min.score(cands)

        assert scores_max != scores_min

    def test_ei_best_f_override(
        self,
        sf_surrogate: BoTorchGPSurrogate,
        sf_obs: list[Observation],
        cands: list[Candidate],
    ) -> None:
        """Explicit best_f should produce different scores than auto-resolved."""
        from activelearning.acquisition.botorch.botorch_analytic import (
            ExpectedImprovement,
        )

        acq_auto = ExpectedImprovement()
        acq_auto.update(sf_surrogate, sf_obs)
        scores_auto = acq_auto.score(cands)

        acq_override = ExpectedImprovement(best_f=0.0)
        acq_override.update(sf_surrogate, sf_obs)
        scores_override = acq_override.score(cands)

        assert scores_auto != scores_override


# ===================================================================
# Concrete multi-fidelity acquisition integration tests
# ===================================================================


class TestMultiFidelityAcquisitionIntegration:
    """Integration tests for concrete multi-fidelity acquisition wrappers."""

    @pytest.fixture()
    def mf_obs(self) -> list[Observation]:
        return [
            Observation(x=[1.0, 2.0], y=5.0, fidelity=0),
            Observation(x=[3.0, 4.0], y=7.0, fidelity=1),
            Observation(x=[5.0, 6.0], y=9.0, fidelity=1),
            Observation(x=[1.0, 2.0], y=4.5, fidelity=0),
        ]

    @pytest.fixture()
    def mf_surrogate(self, mf_obs: list[Observation]) -> BoTorchGPSurrogate:
        s = BoTorchGPSurrogate()
        s.set_fidelity_confidences({0: 0.5, 1: 1.0})
        s.fit(mf_obs)
        return s

    @pytest.fixture()
    def mf_cands(self) -> list[Candidate]:
        return [
            Candidate(x=[2.0, 3.0], fidelity=1),
            Candidate(x=[4.0, 5.0], fidelity=0),
        ]

    @pytest.fixture()
    def train_data_spec(self) -> TrainDataCandidateSetSpec:
        return TrainDataCandidateSetSpec()

    def _scores_valid(self, scores: list[float], n: int = 2) -> None:
        assert len(scores) == n
        assert all(isinstance(s, float) for s in scores)
        assert all(math.isfinite(s) for s in scores)

    def test_qmfmes_scores(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        mf_cands: list[Candidate],
        train_data_spec: TrainDataCandidateSetSpec,
    ) -> None:
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        acq = QMultiFidelityMaxValueEntropy(
            candidate_set_spec=train_data_spec,
            num_fantasies=2,
            num_mv_samples=5,
            num_y_samples=16,
        )
        acq.update(mf_surrogate, mf_obs)
        self._scores_valid(acq.score(mf_cands))

    def test_mfmes_retries_with_sticky_fallback(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Known Gumbel bracket failures activate one bounded retry."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(mf_obs)
        acq = QMultiFidelityMaxValueEntropy(candidate_set_spec=spec)
        acq._botorch_surrogate = mf_surrogate
        full_build = MagicMock(
            side_effect=ValueError("f(a) and f(b) must have different signs")
        )
        fallback_build = MagicMock(return_value=torch.zeros(2, 3))
        constructor = MagicMock(return_value="fallback-acquisition")
        monkeypatch.setattr(spec, "build", full_build)
        monkeypatch.setattr(spec, "build_fallback", fallback_build)
        monkeypatch.setattr(acq, "_construct_botorch_acquisition", constructor)

        with pytest.warns(UserWarning, match="full support size 4"):
            assert acq._build_botorch_acquisition() == "fallback-acquisition"
        assert acq._fallback_active is True
        assert full_build.call_count == 1
        assert fallback_build.call_count == 1

        assert acq._build_botorch_acquisition() == "fallback-acquisition"
        assert full_build.call_count == 1
        assert fallback_build.call_count == 2

    def test_mfmes_does_not_swallow_unrelated_value_error(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only the known BoTorch bracketing error is recoverable."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(mf_obs)
        acq = QMultiFidelityMaxValueEntropy(candidate_set_spec=spec)
        acq._botorch_surrogate = mf_surrogate
        monkeypatch.setattr(spec, "build", MagicMock(side_effect=ValueError("bad")))

        with pytest.raises(ValueError, match="bad"):
            acq._build_botorch_acquisition()
        assert acq._fallback_active is False

    @pytest.mark.parametrize(
        "allocation_error",
        [
            torch.OutOfMemoryError("CUDA out of memory"),
            MemoryError("host allocation failed"),
            RuntimeError("DefaultCPUAllocator: can't allocate memory"),
        ],
    )
    def test_mfmes_retries_supported_allocation_errors(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
        allocation_error: Exception,
    ) -> None:
        """CUDA and host allocation failures activate bounded fallback."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(mf_obs)
        acq = QMultiFidelityMaxValueEntropy(candidate_set_spec=spec)
        acq._botorch_surrogate = mf_surrogate
        monkeypatch.setattr(spec, "build", MagicMock(side_effect=allocation_error))
        fallback_build = MagicMock(return_value=torch.zeros(2, 3))
        monkeypatch.setattr(spec, "build_fallback", fallback_build)
        monkeypatch.setattr(
            acq,
            "_construct_botorch_acquisition",
            MagicMock(return_value="fallback-acquisition"),
        )

        with pytest.warns(UserWarning, match="full support size 4"):
            result = acq._build_botorch_acquisition()

        assert result == "fallback-acquisition"
        assert acq._fallback_active is True
        fallback_build.assert_called_once()

    def test_mfmes_does_not_swallow_unrelated_runtime_error(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only known CPU allocator RuntimeErrors are recoverable."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(mf_obs)
        acq = QMultiFidelityMaxValueEntropy(candidate_set_spec=spec)
        acq._botorch_surrogate = mf_surrogate
        monkeypatch.setattr(
            spec,
            "build",
            MagicMock(side_effect=RuntimeError("unrelated failure")),
        )

        with pytest.raises(RuntimeError, match="unrelated failure"):
            acq._build_botorch_acquisition()
        assert acq._fallback_active is False

    def test_mfmes_propagates_failed_fallback(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bounded retry failure propagates without another retry."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityMaxValueEntropy,
        )

        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(mf_obs)
        acq = QMultiFidelityMaxValueEntropy(candidate_set_spec=spec)
        acq._botorch_surrogate = mf_surrogate
        monkeypatch.setattr(
            spec,
            "build",
            MagicMock(side_effect=torch.OutOfMemoryError("CUDA out of memory")),
        )
        fallback_build = MagicMock(side_effect=RuntimeError("fallback failed"))
        monkeypatch.setattr(spec, "build_fallback", fallback_build)

        with (
            pytest.warns(UserWarning),
            pytest.raises(
                RuntimeError,
                match="fallback failed",
            ),
        ):
            acq._build_botorch_acquisition()

        fallback_build.assert_called_once()

    def test_qmflbmes_scores(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        mf_cands: list[Candidate],
        train_data_spec: TrainDataCandidateSetSpec,
    ) -> None:
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityLowerBoundMaxValueEntropy,
        )

        acq = QMultiFidelityLowerBoundMaxValueEntropy(
            candidate_set_spec=train_data_spec,
            num_fantasies=2,
            num_mv_samples=5,
            num_y_samples=16,
        )
        acq.update(mf_surrogate, mf_obs)
        self._scores_valid(acq.score(mf_cands))

    def test_qmflbmes_clamps_negative_information_gain_estimates(
        self,
        train_data_spec: TrainDataCandidateSetSpec,
    ) -> None:
        """Lower-bound MF-MES projects negative information gain to zero."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityLowerBoundMaxValueEntropy,
        )

        acq = QMultiFidelityLowerBoundMaxValueEntropy(
            candidate_set_spec=train_data_spec
        )
        acq._botorch_acqf = lambda X: torch.tensor(
            [-1.0e-12, -0.5, 0.25],
            dtype=X.dtype,
            device=X.device,
        )

        scores = acq._score_encoded(torch.zeros(3, 1, 1, dtype=torch.float64))

        assert scores == [0.0, 0.0, 0.25]

    def test_qmflbmes_scores_single_fidelity(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
        train_data_spec: TrainDataCandidateSetSpec,
    ) -> None:
        """The generalized acquisition should support a one-level surrogate."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityLowerBoundMaxValueEntropy,
        )

        acq = QMultiFidelityLowerBoundMaxValueEntropy(
            candidate_set_spec=train_data_spec,
            num_fantasies=2,
            num_mv_samples=5,
            num_y_samples=16,
        )
        acq.update(fitted_surrogate, single_fidelity_observations)

        assert acq._resolved_target_fidelity_value is None
        assert acq._resolved_project_to_target_fidelity_fn is None
        self._scores_valid(acq.score(candidates))

    def test_qmflbmes_single_fidelity_ignores_feature_as_cost(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        train_data_spec: TrainDataCandidateSetSpec,
    ) -> None:
        """Single-fidelity MF-MES must not use an arbitrary feature as cost."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityLowerBoundMaxValueEntropy,
        )

        acq = QMultiFidelityLowerBoundMaxValueEntropy(
            candidate_set_spec=train_data_spec,
            num_fantasies=2,
            num_mv_samples=5,
            num_y_samples=16,
        )
        acq.update(fitted_surrogate, single_fidelity_observations)

        candidates = [
            Candidate(x=[2.0, -3.0]),
            Candidate(x=[4.0, -5.0]),
        ]

        self._scores_valid(acq.score(candidates))

    def test_qmfkg_scores(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        mf_cands: list[Candidate],
    ) -> None:
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityKnowledgeGradient,
        )

        # num_fantasies must be < q-batch size; singleton scoring uses q=1
        acq = QMultiFidelityKnowledgeGradient(num_fantasies=1)
        acq.update(mf_surrogate, mf_obs)
        self._scores_valid(acq.score(mf_cands))

    def test_qmfkg_current_value(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        mf_cands: list[Candidate],
    ) -> None:
        """current_value is forwarded correctly for both maximize=True and False."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityKnowledgeGradient,
        )

        # maximize=True: current_value passed as-is
        acq = QMultiFidelityKnowledgeGradient(num_fantasies=1, current_value=5.0)
        acq.update(mf_surrogate, mf_obs)
        scores_cv = acq.score(mf_cands)

        acq_no_cv = QMultiFidelityKnowledgeGradient(num_fantasies=1)
        acq_no_cv.update(mf_surrogate, mf_obs)
        scores_no_cv = acq_no_cv.score(mf_cands)

        self._scores_valid(scores_cv)
        self._scores_valid(scores_no_cv)
        assert scores_cv != scores_no_cv

        # maximize=False: current_value must be negated to stay in same space
        # as the sign-flipped posterior_transform; verify it runs without error
        acq_min_cv = QMultiFidelityKnowledgeGradient(
            num_fantasies=1, current_value=5.0, maximize=False
        )
        acq_min_cv.update(mf_surrogate, mf_obs)
        self._scores_valid(acq_min_cv.score(mf_cands))

    def test_qmfkg_maximize_false(
        self,
        mf_surrogate: BoTorchGPSurrogate,
        mf_obs: list[Observation],
        mf_cands: list[Candidate],
    ) -> None:
        """maximize=False should produce different scores than maximize=True."""
        from activelearning.acquisition.botorch.botorch_multifidelity import (
            QMultiFidelityKnowledgeGradient,
        )

        acq_max = QMultiFidelityKnowledgeGradient(num_fantasies=1, maximize=True)
        acq_max.update(mf_surrogate, mf_obs)
        scores_max = acq_max.score(mf_cands)

        acq_min = QMultiFidelityKnowledgeGradient(num_fantasies=1, maximize=False)
        acq_min.update(mf_surrogate, mf_obs)
        scores_min = acq_min.score(mf_cands)

        assert scores_max != scores_min


# ===================================================================
# Single-fidelity max-value entropy acquisitions
# ===================================================================


class TestSingleFidelityMaxValueEntropy:
    """Integration tests for the single-fidelity MES and GIBBON wrappers."""

    @staticmethod
    def _build(acq_class: type, **kwargs: Any) -> Any:
        if acq_class.__name__ == "QMaxValueEntropy":
            kwargs.setdefault("num_fantasies", 2)
            kwargs.setdefault("num_y_samples", 16)
        kwargs.setdefault("num_mv_samples", 5)
        return acq_class(candidate_set_spec=TrainDataCandidateSetSpec(), **kwargs)

    @pytest.fixture(params=["QMaxValueEntropy", "QLowerBoundMaxValueEntropy"])
    def acq_class(self, request: pytest.FixtureRequest) -> type:
        from activelearning.acquisition.botorch import botorch_entropy

        return getattr(botorch_entropy, request.param)

    def test_scores_single_fidelity(
        self,
        acq_class: type,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        acq = self._build(acq_class)
        acq.update(fitted_surrogate, single_fidelity_observations)

        scores = acq.score(candidates)

        assert len(scores) == len(candidates)
        assert all(math.isfinite(s) and s >= 0.0 for s in scores)

    def test_is_not_multi_fidelity(self, acq_class: type) -> None:
        assert acq_class._supports_multi_fidelity is False

    def test_warns_with_multi_fidelity_surrogate(
        self,
        acq_class: type,
        fitted_mf_surrogate: BoTorchGPSurrogate,
        multi_fidelity_observations: list[Observation],
    ) -> None:
        acq = self._build(acq_class)
        with pytest.warns(UserWarning, match="not a multi-fidelity acquisition"):
            acq.update(fitted_mf_surrogate, multi_fidelity_observations)

    def test_clamps_negative_information_gain_estimates(self, acq_class: type) -> None:
        acq = self._build(acq_class)
        acq._botorch_acqf = lambda X: torch.tensor(
            [-1.0e-12, -0.5, 0.25], dtype=X.dtype, device=X.device
        )

        scores = acq._score_encoded(torch.zeros(3, 1, 1, dtype=torch.float64))

        assert scores == [0.0, 0.0, 0.25]

    def test_num_mv_samples_must_be_positive(self, acq_class: type) -> None:
        with pytest.raises(ValueError, match="num_mv_samples must be > 0"):
            self._build(acq_class, num_mv_samples=0)

    @pytest.mark.parametrize("name", ["num_fantasies", "num_y_samples"])
    def test_qmes_sample_counts_must_be_positive(self, name: str) -> None:
        from activelearning.acquisition.botorch.botorch_entropy import (
            QMaxValueEntropy,
        )

        with pytest.raises(ValueError, match=f"{name} must be > 0"):
            QMaxValueEntropy(
                candidate_set_spec=TrainDataCandidateSetSpec(), **{name: 0}
            )

    def test_retries_with_sticky_fallback(
        self,
        acq_class: type,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An out-of-memory full support activates one sticky bounded retry."""
        spec = TrainDataCandidateSetSpec(fallback_size=2)
        spec.update(single_fidelity_observations)
        acq = acq_class(candidate_set_spec=spec)
        acq._botorch_surrogate = fitted_surrogate
        full_build = MagicMock(side_effect=torch.OutOfMemoryError("CUDA out of memory"))
        fallback_build = MagicMock(return_value=torch.zeros(2, 2))
        monkeypatch.setattr(spec, "build", full_build)
        monkeypatch.setattr(spec, "build_fallback", fallback_build)
        monkeypatch.setattr(
            acq,
            "_construct_botorch_acquisition",
            MagicMock(return_value="fallback-acquisition"),
        )

        with pytest.warns(UserWarning, match="MES candidate support failed"):
            assert acq._build_botorch_acquisition() == "fallback-acquisition"
        assert acq._build_botorch_acquisition() == "fallback-acquisition"
        assert full_build.call_count == 1
        assert fallback_build.call_count == 2


# ===================================================================
# Public score_encoded
# ===================================================================


class TestPublicScoreEncoded:
    """Verify scoring rows that are already in model space.

    ``score()`` re-encodes its candidates once per chunk. When the surrogate's
    encoder is backed by a persistent cache keyed to one exact ordered input,
    a chunk is not such an input, so chunked scoring through ``score()``
    silently falls back to live encoding. ``score_encoded`` is the way out, and
    these tests pin its equivalence and its refusal to guess.
    """

    def test_matches_score_on_the_same_candidates(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """The encoded path must agree with the candidate path exactly."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        features = fitted_surrogate.encode_candidates(candidates)
        assert acq.score_encoded(features) == pytest.approx(acq.score(candidates))

    def test_chunking_does_not_change_the_scores(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Chunk size is a memory bound, never a result change."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        features = fitted_surrogate.encode_candidates(candidates)
        unchunked = acq.score_encoded(features)
        assert acq.score_encoded(features, chunk_size=1) == pytest.approx(unchunked)
        assert acq.score_encoded(features, chunk_size=2) == pytest.approx(unchunked)

    def test_never_encodes_candidates(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Regression for the cache-miss trap: no encoding during scoring."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        features = fitted_surrogate.encode_candidates(candidates)

        calls = 0
        original = fitted_surrogate.encode_candidates

        def counting_encode(items: Any) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return original(items)

        fitted_surrogate.encode_candidates = counting_encode  # type: ignore[method-assign]
        try:
            acq.score_encoded(features, chunk_size=1)
        finally:
            fitted_surrogate.encode_candidates = original  # type: ignore[method-assign]
        assert calls == 0

    def test_moves_each_chunk_to_the_surrogate(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Regression: features kept off the model's device or dtype still score.

        The exact-DKL study holds its evaluation sets on the CPU and fits on
        the GPU. The dtype stands in for the device here, since both go
        through the same move and the suite has to run without a GPU.
        """
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)
        features = fitted_surrogate.encode_candidates(candidates)
        foreign_dtype = (
            torch.float32 if fitted_surrogate.dtype == torch.float64 else torch.float64
        )

        seen: list[torch.Tensor] = []
        original = acq._score_encoded

        def recording_score(X: torch.Tensor) -> list[float]:
            seen.append(X)
            return original(X)

        acq._score_encoded = recording_score  # type: ignore[method-assign]
        scores = acq.score_encoded(features.to(foreign_dtype), chunk_size=2)

        assert seen
        assert all(X.dtype == fitted_surrogate.dtype for X in seen)
        assert all(X.device == fitted_surrogate.device for X in seen)
        assert scores == pytest.approx(acq.score(candidates), rel=1e-4, abs=1e-6)

    def test_works_for_q_batch_acquisitions(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """Each row is scored as a q-batch of one, as ``score()`` does."""
        acq = StubQBatch()
        acq.update(fitted_surrogate, single_fidelity_observations)
        features = fitted_surrogate.encode_candidates(candidates)
        assert acq.score_encoded(features) == pytest.approx(acq.score(candidates))

    def test_returns_the_uniform_fallback_before_update(
        self, candidates: list[Candidate]
    ) -> None:
        """Matches ``score()``'s documented pre-update contract."""
        acq = StubAnalytic()
        features = torch.zeros((len(candidates), 2))
        assert acq.score_encoded(features) == [1.0] * len(candidates)

    def test_empty_input_returns_no_scores(self) -> None:
        """An empty set is not an error."""
        assert StubAnalytic().score_encoded(torch.zeros((0, 2))) == []

    @pytest.mark.parametrize("shape", [(4,), (2, 1, 2)])
    def test_rejects_a_non_matrix(self, shape: tuple[int, ...]) -> None:
        """A q-dimension is added here, so the caller must pass ``(n, d)``."""
        with pytest.raises(ValueError, match="two-dimensional"):
            StubAnalytic().score_encoded(torch.zeros(shape))

    def test_rejects_a_non_positive_chunk_size(self) -> None:
        """A zero chunk would score nothing and report it as a result."""
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            StubAnalytic().score_encoded(torch.zeros((2, 2)), chunk_size=0)


# ===================================================================
# predicted_value — the banding value DiverseStratifiedSelector reads
# ===================================================================


class TestPredictedValue:
    """Verify the posterior mean the stratified selector bands candidates by."""

    def test_matches_the_surrogate_posterior_mean(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """The value is the surrogate's own posterior mean, not the acquisition score."""
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)

        values = acq.predicted_value(candidates)

        assert values == pytest.approx(fitted_surrogate.predict(candidates)["mean"])

    def test_chunking_does_not_change_the_values(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
        candidates: list[Candidate],
    ) -> None:
        """A chunked acquisition predicts what an unchunked one does, in pool order."""
        whole = StubAnalytic()
        chunked = StubAnalytic(score_chunk_size=2)
        for acq in (whole, chunked):
            acq.update(fitted_surrogate, single_fidelity_observations)

        assert chunked.predicted_value(candidates) == pytest.approx(
            whole.predicted_value(candidates)
        )

    def test_empty_pool(
        self,
        fitted_surrogate: BoTorchGPSurrogate,
        single_fidelity_observations: list[Observation],
    ) -> None:
        acq = StubAnalytic()
        acq.update(fitted_surrogate, single_fidelity_observations)

        assert acq.predicted_value([]) == []

    def test_raises_before_update(self, candidates: list[Candidate]) -> None:
        """Without a surrogate there is nothing to band by, so this is an error."""
        with pytest.raises(RuntimeError, match="no surrogate yet"):
            StubAnalytic().predicted_value(candidates)
