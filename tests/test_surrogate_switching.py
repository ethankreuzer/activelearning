"""ExactGP to ELBO switching, and reloading a saved ELBO fit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from activelearning.runtime import RuntimeContext
from activelearning.surrogate.config import VariationalGPTrainingConfig
from activelearning.surrogate.encoder import FixedEncoder
from activelearning.surrogate.subset_gp import load_fit
from activelearning.surrogate.switching import SwitchingSurrogate
from activelearning.surrogate.variational_gp import VariationalGPSurrogate
from activelearning.utils.types import Candidate, Observation

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPOSITORY_ROOT / "config" / "ampc"


class _Model:
    """Record what the wrapper asks of a model."""

    def __init__(self) -> None:
        self.fitted_sizes: list[int] = []
        self.first_fit_index: int | None = None

    def fit(self, observations):
        self.fitted_sizes.append(len(observations))

    def set_first_fit_index(self, index):
        self.first_fit_index = index

    def is_fitted(self):
        return bool(self.fitted_sizes)

    def get_fit_profiling(self):
        return {}


def _rows(count: int) -> list[Observation]:
    return [
        Observation(x=[i / count, (i % 3) / 3], y=i / count, fidelity=0)
        for i in range(count)
    ]


def test_switches_once_when_rows_exceed_the_threshold() -> None:
    first, second = _Model(), _Model()
    surrogate = SwitchingSurrogate(
        first, second, switch_above=5, initial_reward_k=250, switched_reward_k=300
    )

    surrogate.fit(_rows(4))
    surrogate.fit(_rows(5))  # At the threshold, still the first model.

    assert surrogate.active_surrogate() is first
    assert surrogate.reward_calibration_k() == 250

    surrogate.fit(_rows(6))
    surrogate.fit(_rows(9))

    assert surrogate.active_surrogate() is second
    assert surrogate.reward_calibration_k() == 300
    assert first.fitted_sizes == [4, 5]
    assert second.fitted_sizes == [6, 9]  # Every row, never a subset.
    assert second.first_fit_index == 2
    assert surrogate.get_fit_profiling() == {
        "profiling/surrogate/switching_is_switched": 1.0
    }


class _NumericEncoder(FixedEncoder):
    feature_dim = 2

    def encode(self, values, *, device):
        return torch.as_tensor(values, dtype=torch.float32, device=device)


def _elbo(**kwargs) -> VariationalGPSurrogate:
    surrogate = VariationalGPSurrogate(
        encoder=_NumericEncoder(),
        training_params=VariationalGPTrainingConfig(
            epochs=3, lr=1e-2, batch_size=4
        ),
        num_inducing=4,
        ard=False,
        lengthscale_prior=True,
        noise_prior=True,
        scale_inputs=True,
        prior_mean=0.1,
        **kwargs,
    )
    surrogate.bind_runtime_context(RuntimeContext(dtype=torch.float32))
    return surrogate


def test_each_elbo_fit_is_saved_and_reloads_to_the_same_predictions(
    tmp_path: Path,
) -> None:
    surrogate = _elbo(checkpoint_dir=tmp_path)
    surrogate.set_first_fit_index(5)
    probe = [Candidate(x=[0.2, 0.3], fidelity=0), Candidate(x=[0.9, 0.0], fidelity=0)]

    surrogate.fit(_rows(10))
    first = surrogate.predict(probe)
    surrogate.fit(_rows(14))
    second = surrogate.predict(probe)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        f"{stem}_fit_{index:04d}.{suffix}"
        for stem, suffix in (
            ("gp_state", "pt"),
            ("training_features", "npy"),
            ("training_subset", "csv"),
        )
        for index in (5, 6)
    ]
    for index, expected in ((5, first), (6, second)):
        restored = load_fit(tmp_path, index, _elbo())
        assert restored.predict(probe)["mean"] == pytest.approx(expected["mean"])
        assert restored.predict(probe)["std"] == pytest.approx(expected["std"])


def test_elbo_reports_its_hyperparameters_after_a_fit() -> None:
    surrogate = _elbo()
    assert surrogate.drain_round_diagnostics(include_figures=True, max_points=10) == (
        {},
        {},
    )

    surrogate.fit(_rows(10))
    metrics, figures = surrogate.drain_round_diagnostics(
        include_figures=True, max_points=10
    )

    prefix = "surrogate/fixed_feature_gp/hyperparameters/"
    assert metrics and all(key.startswith(prefix) for key in metrics)
    assert {prefix + "noise", prefix + "outputscale"} <= set(metrics)
    assert figures == {}


def test_elbo_predict_reports_the_latent_std() -> None:
    surrogate = _elbo()
    surrogate.fit(_rows(10))
    probe = [Candidate(x=[0.2, 0.3], fidelity=0), Candidate(x=[0.9, 0.0], fidelity=0)]
    features = surrogate.encode_candidates(probe)

    std = surrogate.predict(probe)["std"]
    latent = surrogate.predict_encoded(features, observation_noise=False)["std"]
    total = surrogate.predict_encoded(features)["std"]

    assert std == pytest.approx(latent.tolist(), rel=1e-4)
    assert all(a < b for a, b in zip(std, total.tolist(), strict=True))


def test_elbo_settings_are_complete_and_unchanged_by_a_refit() -> None:
    surrogate = _elbo()
    assert surrogate.get_resolved_settings() == {}

    surrogate.fit(_rows(10))
    first = surrogate.get_resolved_settings()
    surrogate.fit(_rows(14))

    assert surrogate.get_resolved_settings() == first
    json.dumps(first, allow_nan=False)
    assert first["marginal_log_likelihood_class"] == "VariationalELBO"
    assert first["variational"]["inducing_points"]["count"] == 4
    assert first["mean"] == {
        "class": "gpytorch.means.constant_mean.ConstantMean",
        "fixed": True,
        "pinned_value_original_scale": 0.1,
    }
    assert first["fit"]["epochs"] == 3
    assert "covar_module.base_kernel.lengthscale" in first["initial_hyperparameters"]
    assert any(key.startswith("likelihood.") for key in first["priors"])


def test_restoring_writes_nothing(tmp_path: Path) -> None:
    saved = tmp_path / "saved"
    _elbo(checkpoint_dir=saved).fit(_rows(10))
    other = tmp_path / "other"

    load_fit(saved, 0, _elbo(checkpoint_dir=other))

    assert not other.exists()


def _load(*overlays: str, extra: tuple[str, ...] = ()):
    main = pytest.importorskip("activelearning.main")
    paths = [CONFIGS / "subset_fixed_gp.yaml"]
    paths += [CONFIGS / "overrides" / name for name in overlays]
    _, cfg, _, _ = main.process_arguments([*map(str, paths), *extra])
    return cfg


def test_the_three_run_configs_agree() -> None:
    exact = _load()
    elbo = _load("null_surrogate.yaml", "surrogate_elbo.yaml")
    switching = _load("null_surrogate.yaml", "surrogate_switching.yaml")

    assert switching.surrogate.initial == exact.surrogate
    assert switching.surrogate.switched == elbo.surrogate
    assert switching.surrogate.switch_above == exact.surrogate.training_subset.size
    assert exact.sampler.reward_calibration.k == 250
    assert elbo.sampler.reward_calibration.k == 300
    assert switching.surrogate.initial_reward_k == 250
    assert switching.surrogate.switched_reward_k == 300
    # The surrogate and its K are the only differences between the three runs.
    for other in (elbo, switching):
        for field in ("dataset", "acquisition", "oracle", "selector", "budget"):
            assert getattr(other, field) == getattr(exact, field)


def test_switching_rejects_an_exact_gp_that_would_subset() -> None:
    with pytest.raises((ValueError, SystemExit)):
        _load(
            "null_surrogate.yaml",
            "surrogate_switching.yaml",
            extra=("surrogate.switch_above=40001",),
        )
