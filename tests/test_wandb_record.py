"""The run record must state the exact configuration of the three models.

Surrogate, acquisition and sampler settings reach the tracker two ways: the
validated config (``effective``) holds what a user can set, and each built
object's ``get_resolved_settings()`` (``resolved_<component>``) holds what it
computes with beyond that. The tests here fail when a setting could miss both:
a constructor parameter no config field names, a config field that never reaches
the object, or a library default or code constant absent from the record.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import gpytorch
import linear_operator.utils.lanczos
import pytest
import torch
from omegaconf import OmegaConf
from torch import Tensor

from activelearning.acquisition.botorch.botorch_entropy import (
    QLowerBoundMaxValueEntropy,
)
from activelearning.acquisition.botorch.candidate_set import TrainDataCandidateSetSpec
from activelearning.config import ActiveLearningConfig
from activelearning.main import (
    _directory_code_digest,
    _effective_config,
    _file_record,
    _git_working_tree_state,
    _save_uncommitted_diff,
    _untracked_code_files,
    main,
    process_arguments,
)
from activelearning.monitoring.keys import validate_log_key
from activelearning.monitoring.resolved_settings import ResolvedSettingsRecorder
from activelearning.sampler.reward_calibration import RewardCalibrationSettings
from activelearning.sampler.s3gfn.replay_buffer import ReplayBuffer
from activelearning.sampler.s3gfn.resolved_settings import _cached_revision
from activelearning.surrogate.encoder import FixedEncoder
from activelearning.surrogate.fixed_feature_gp import FixedFeatureGPSurrogate
from activelearning.surrogate.subset_gp import SubsetFixedFeatureGPSurrogate
from activelearning.surrogate.training_subset import (
    FullArchiveSubsetSelector,
    StratifiedFPSSubsetSelector,
)
from activelearning.utils.config_loader import load_and_parse
from activelearning.utils.types import Observation
from activelearning.utils.unknown_settings import UnknownSettingError

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
AL_CONFIG = REPOSITORY_ROOT / "config/ampc/subset_fixed_gp.yaml"
FULL_ARCHIVE = REPOSITORY_ROOT / "config/ampc/overrides/full_archive.yaml"
SMILES = ("C", "CC", "CCO", "CCN", "CCCO", "OCCO", "NCCN", "CCCCC")


class _SmilesFeatureEncoder(FixedEncoder):
    """Map SMILES to four character-count features."""

    feature_dim = 4

    def encode(self, values: Sequence[Any], *, device: torch.device) -> Tensor:
        """Count atoms by element, plus the string length."""
        return torch.tensor(
            [
                [len(value), value.count("C"), value.count("O"), value.count("N")]
                for value in values
            ],
            dtype=torch.float32,
            device=device,
        )


def _observations() -> list[Observation]:
    return [
        Observation(x=smiles, y=0.3 * smiles.count("C") - 0.5 * smiles.count("O"))
        for smiles in SMILES
    ]


@pytest.fixture(scope="module")
def al_config() -> ActiveLearningConfig:
    return load_and_parse(AL_CONFIG, ActiveLearningConfig)


# -- Every setting has a place in the config ---------------------------------


def _model_classes() -> dict[str, tuple[type, Any]]:
    """Each object of the AL run, with the config that builds it."""
    from activelearning.applications.molecules.minimol_ampc_encoder import (
        MiniMolAmpcSmilesFixedEncoder,
    )
    from activelearning.sampler.s3gfn.sampler import S3GFNSampler
    from activelearning.surrogate.feature_store import FeatureStoreEncoder

    return {
        "surrogate": (SubsetFixedFeatureGPSurrogate, lambda c: c.surrogate),
        "feature_store": (FeatureStoreEncoder, lambda c: c.surrogate.encoder),
        "minimol": (
            MiniMolAmpcSmilesFixedEncoder,
            lambda c: c.surrogate.encoder.inner,
        ),
        "training_subset": (
            StratifiedFPSSubsetSelector,
            lambda c: c.surrogate.training_subset,
        ),
        "acquisition": (QLowerBoundMaxValueEntropy, lambda c: c.acquisition),
        "candidate_set": (
            TrainDataCandidateSetSpec,
            lambda c: c.acquisition.candidate_set_spec,
        ),
        "sampler": (S3GFNSampler, lambda c: c.sampler),
        "reward_calibration": (
            RewardCalibrationSettings,
            lambda c: c.sampler.reward_calibration,
        ),
    }


#: Config fields a constructor takes under another name.
_RENAMED = {("surrogate", "training_subset"): "selector"}
#: Config fields that deliberately never reach the object, with the reason.
_CONFIG_ONLY = {
    ("surrogate", "state_path"): "the config's validator rejects it",
    ("sampler", "performance_mode"): "expands into other fields before validation",
}
#: Constructor parameters no config field sets, with where they are recorded.
_NOT_CONFIGURABLE = {
    ("acquisition", "target_fidelity_value"): "recorded in resolved_acquisition",
    ("acquisition", "project_to_target_fidelity_fn"): (
        "a function, never set from a config"
    ),
}
_NAMES = (
    "surrogate",
    "feature_store",
    "minimol",
    "training_subset",
    "acquisition",
    "candidate_set",
    "sampler",
    "reward_calibration",
)


def _constructor_parameters(cls: type) -> set[str]:
    """Every named parameter, following ``**kwargs`` up the class hierarchy."""
    names: set[str] = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        parameters = inspect.signature(init).parameters.values()
        names |= {
            parameter.name
            for parameter in parameters
            if parameter.name != "self"
            and parameter.kind
            not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        }
        if not any(p.kind == p.VAR_KEYWORD for p in parameters):
            break
    return names


def _config_fields(config: Any) -> set[str]:
    return set(type(config).model_fields) - {"type"}


@pytest.mark.parametrize("name", _NAMES)
def test_every_constructor_parameter_is_a_config_field(
    name: str, al_config: ActiveLearningConfig
) -> None:
    """A new parameter without a config field would be missing from W&B."""
    cls, select = _model_classes()[name]
    configured = {
        _RENAMED.get((name, field), field) for field in _config_fields(select(al_config))
    }

    unrecorded = {
        parameter
        for parameter in _constructor_parameters(cls) - configured
        if (name, parameter) not in _NOT_CONFIGURABLE
    }

    assert not unrecorded, (
        f"{cls.__name__} parameters that no config field sets: {sorted(unrecorded)}. "
        "Add a config field, or record them in get_resolved_settings() and list "
        "them in _NOT_CONFIGURABLE."
    )


@pytest.mark.parametrize("name", _NAMES)
def test_every_config_field_reaches_the_object(
    name: str,
    al_config: ActiveLearningConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A field build() drops would be logged with a value the run never used."""
    received: dict[type, set[str]] = {}

    def capture(cls: type) -> None:
        signature = inspect.signature(cls.__init__)

        def fake_init(self: Any, *args: Any, **kwargs: Any) -> None:
            arguments = dict(signature.bind(self, *args, **kwargs).arguments)
            arguments.update(arguments.pop("kwargs", {}))
            received[cls] = set(arguments) - {"self"}

        monkeypatch.setattr(cls, "__init__", fake_init)

    classes = _model_classes()
    for cls, _ in classes.values():
        capture(cls)
    cls, select = classes[name]
    config = select(al_config)

    config.build()

    expected = {
        _RENAMED.get((name, field), field)
        for field in _config_fields(config)
        if (name, field) not in _CONFIG_ONLY
    }
    assert not expected - received[cls], (
        f"{type(config).__name__}.build() does not pass: "
        f"{sorted(expected - received[cls])}"
    )


def test_the_subset_gp_receives_its_kernel_options(
    al_config: ActiveLearningConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both were once dropped, so the config said one kernel and ran another."""
    config = al_config.surrogate.model_copy(
        update={"ard": False, "lengthscale_prior": False, "constant_kernel": True}
    )
    monkeypatch.setattr(
        type(config.encoder), "build", lambda self: _SmilesFeatureEncoder()
    )

    surrogate = config.build()
    # Past the subset selection, which this test is not about.
    FixedFeatureGPSurrogate.fit(surrogate, _observations())
    settings = surrogate.get_resolved_settings()

    assert [child["class"] for child in settings["kernel"]["kernels"]][-1] == (
        "ConstantKernel"
    )
    assert not any("lengthscale_prior" in name for name in settings["priors"])


# -- The effective config -----------------------------------------------------


def test_effective_config_does_not_show_an_unused_beta(
    al_config: ActiveLearningConfig,
) -> None:
    effective = _effective_config(al_config)
    sampler = effective["sampler"]

    assert sampler["beta"] == "calibrated each round"
    assert sampler["log_score_floor"] == "calibrated each round"
    assert sampler["reward_calibration"]["k"] == 250
    for section, config in (
        ("sampler", al_config.sampler),
        ("surrogate", al_config.surrogate),
        ("acquisition", al_config.acquisition),
    ):
        assert set(effective[section]) == set(type(config).model_fields), section


def test_effective_config_keeps_a_fixed_beta(al_config: ActiveLearningConfig) -> None:
    sampler = al_config.sampler.model_copy(
        update={"reward_calibration": None, "beta": 0.25}
    )
    config = al_config.model_copy(update={"sampler": sampler})

    assert _effective_config(config)["sampler"]["beta"] == 0.25


# -- The built objects ---------------------------------------------------------


@pytest.fixture
def fitted_surrogate() -> SubsetFixedFeatureGPSurrogate:
    surrogate = SubsetFixedFeatureGPSurrogate(
        _SmilesFeatureEncoder(),
        selector=FullArchiveSubsetSelector(top_threshold=0.5, max_size=100),
        ard=False,
        kernel="matern",
        outputscale=True,
        prior_mean=0.1,
        max_cholesky_size=40_000,
    )
    surrogate.fit(_observations())
    return surrogate


def test_surrogate_record_has_every_prior_and_bound(
    fitted_surrogate: SubsetFixedFeatureGPSurrogate,
) -> None:
    settings = fitted_surrogate.get_resolved_settings()
    model = fitted_surrogate.get_model()

    assert set(settings["priors"]) == {entry[0] for entry in model.named_priors()}
    assert set(settings["constraints"]) == {
        name for name, _ in model.named_constraints()
    }
    # The values too, not only the names.
    (lengthscale_prior,) = [
        prior
        for name, prior in settings["priors"].items()
        if name.endswith("lengthscale_prior")
    ]
    assert lengthscale_prior["scale"] == pytest.approx(math.sqrt(3))
    assert "loc" in lengthscale_prior
    assert any(
        "Softplus" in str(constraint["transform"])
        or "softplus" in str(constraint["transform"])
        for constraint in settings["constraints"].values()
    )
    assert settings["kernel"]["class"] == "ScaleKernel"
    assert settings["kernel"]["base_kernel"] == {"class": "MaternKernel", "nu": 2.5}
    assert settings["mean"] == {
        "class": "gpytorch.means.constant_mean.ConstantMean",
        "fixed": True,
        "pinned_value_original_scale": 0.1,
    }
    assert settings["initial_hyperparameters"]["covar_module.outputscale"] == (
        pytest.approx(1.0)
    )
    assert settings["training_subset"]["class"] == "FullArchiveSubsetSelector"
    assert settings["encoder"]["feature_dim"] == 4
    json.dumps(settings, allow_nan=False)


def test_surrogate_record_has_the_fit_and_numerical_defaults(
    fitted_surrogate: SubsetFixedFeatureGPSurrogate,
) -> None:
    settings = fitted_surrogate.get_resolved_settings()

    fit = settings["fit"]
    assert fit["method"] == "L-BFGS-B"
    assert fit["max_attempts"] == 5
    assert {"ftol", "gtol", "maxiter", "maxls"} <= set(fit["optimizer_options"])
    numerics = settings["numerics"]
    assert numerics["fit"]["max_cholesky_size"] == 40_000
    assert numerics["prediction"]["fast_pred_var"] is True
    # Importing BoTorch turns GPyTorch's iterative methods off.
    assert numerics["prediction"]["fast_computations"] == {
        "solves": False,
        "covar_root_decomposition": False,
        "log_prob": False,
    }


@pytest.mark.parametrize(
    "iterative_on", [False, True], ids=["botorch-settings", "iterative-forced-on"]
)
def test_surrogate_record_names_the_solvers_that_run(
    iterative_on: bool,
    fitted_surrogate: SubsetFixedFeatureGPSurrogate,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above the size limit, the record must match what is actually called.

    The forced case is the control: it shows that the two spies do see the
    iterative methods when they run.
    """
    called: set[str] = set()

    def spy(module: Any, name: str) -> None:
        original = getattr(module, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            called.add(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    spy(linear_operator.utils, "linear_cg")
    spy(linear_operator.utils.lanczos, "lanczos_tridiag")
    switches = (
        gpytorch.settings.fast_computations(
            covar_root_decomposition=True, log_prob=True, solves=True
        )
        if iterative_on
        else nullcontext()
    )
    features = fitted_surrogate.get_train_data()[0][:3]

    # A limit below the eight training rows, as a real training set exceeds 4096.
    with gpytorch.settings.max_cholesky_size(4), switches:
        # Drop cached solves, so this prediction computes its own.
        fitted_surrogate.get_model().prediction_strategy = None
        fitted_surrogate.predict_encoded(features)
        ran = set(called)
        record = fitted_surrogate.get_resolved_settings()["numerics"]["prediction"]

    assert ran == ({"linear_cg", "lanczos_tridiag"} if iterative_on else set())
    if iterative_on:
        assert record["mean_solve"] == "preconditioned conjugate gradients"
        assert record["variance_method"].startswith("Lanczos (LOVE)")
        assert {"eval_cg_tolerance", "max_root_decomposition_size"} <= set(record)
    else:
        assert record["mean_solve"] == "cholesky"
        assert record["variance_method"] == "cholesky"
        assert not {"eval_cg_tolerance", "max_root_decomposition_size"} & set(record)


def _acquisition(
    surrogate: SubsetFixedFeatureGPSurrogate, spec: TrainDataCandidateSetSpec
) -> QLowerBoundMaxValueEntropy:
    acquisition = QLowerBoundMaxValueEntropy(
        candidate_set_spec=spec, num_mv_samples=3, log_space=True
    )
    acquisition.update(surrogate, _observations())
    return acquisition


def test_acquisition_record_and_candidate_set_sizes(
    fitted_surrogate: SubsetFixedFeatureGPSurrogate,
) -> None:
    acquisition = _acquisition(
        fitted_surrogate, TrainDataCandidateSetSpec(fallback_size=4, seed=0)
    )

    settings = acquisition.get_resolved_settings()
    assert settings["num_mv_samples"] == 3
    assert settings["use_gumbel"] is True
    assert settings["information_gain"].endswith("_compute_information_gain")

    metrics, _ = acquisition.drain_round_diagnostics(
        include_figures=False, max_points=1
    )
    rows = len(SMILES)
    assert metrics == {
        "acquisition/candidate_set/support_size": rows,
        # BoTorch appends the GP's training inputs to the support.
        "acquisition/candidate_set/sampled_size": 2 * rows,
        "acquisition/candidate_set/capped": 0,
        "acquisition/candidate_set/fallback_used": 0,
    }
    for key in metrics:
        validate_log_key(key)
    assert acquisition.drain_round_diagnostics(
        include_figures=False, max_points=1
    ) == ({}, {})


def test_a_candidate_set_fallback_is_recorded_and_logged(
    fitted_surrogate: SubsetFixedFeatureGPSurrogate,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = TrainDataCandidateSetSpec(fallback_size=4, seed=0)
    monkeypatch.setattr(spec, "build", MagicMock(side_effect=MemoryError("boom")))

    with caplog.at_level(logging.WARNING), pytest.warns(UserWarning, match="boom"):
        acquisition = _acquisition(fitted_surrogate, spec)

    metrics, _ = acquisition.drain_round_diagnostics(
        include_figures=False, max_points=1
    )
    assert metrics["acquisition/candidate_set/fallback_used"] == 1
    assert metrics["acquisition/candidate_set/support_size"] == 4
    record = acquisition.get_state_dict()["candidate_set"]
    assert record["kind"] == "fallback"
    assert "MemoryError" in record["fallback_error"]
    assert "boom" in caplog.text


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "right"
    init_kwargs: dict[str, Any] = {}

    def __len__(self) -> int:
        return 10


def _tiny_sampler_and_model() -> tuple[Any, Any]:
    """The real sampler and model wrapper around a few-parameter language model."""
    transformers = pytest.importorskip("transformers")
    from activelearning.sampler.s3gfn.model import S3GFNModel
    from activelearning.sampler.s3gfn.sampler import S3GFNSampler

    config = transformers.GPT2Config(
        n_layer=1, n_head=1, n_embd=4, vocab_size=10, bos_token_id=1, eos_token_id=2
    )
    model = S3GFNModel(
        policy=transformers.GPT2LMHeadModel(config),
        prior=transformers.GPT2LMHeadModel(config),
        tokenizer=_TinyTokenizer(),
        loss="vargrad",
    )
    sampler = S3GFNSampler(
        n_samples=2,
        fidelities=[1],
        model_name_or_path="test/not-a-real-model",
        tokenizer_name_or_path="test/not-a-real-tokenizer",
        max_length=8,
        n_train_steps=10,
        num_warmup_steps=2,
        learning_rate=3.0e-4,
        loss="vargrad",
    )
    return sampler, model


def test_sampler_record_has_library_defaults_and_code_constants() -> None:
    sampler, model = _tiny_sampler_and_model()
    optimizer = sampler._build_training_optimizer(model)
    sampler._build_scheduler(optimizer)
    positive, negative = sampler._create_replay_buffers(pad_token_id=0)
    from activelearning.sampler.s3gfn.synthesizability import (
        SAScoreSynthesizability,
    )

    heard: list[dict[str, Any]] = []
    sampler.settings_listener = lambda: heard.append(sampler.get_resolved_settings())
    sampler._report_settings(
        model=model,
        optimizer=optimizer,
        positive_buffer=positive,
        negative_buffer=negative,
        synthesizability=SAScoreSynthesizability(threshold=4.0),
    )

    assert len(heard) == 1
    settings = heard[0]
    # Every generation argument, and the top-k the library adds on its own.
    arguments = model.sampling_arguments(count=1, max_length=8, temperature=1.0)
    del arguments["num_return_sequences"]
    assert arguments.items() <= settings["generation"].items()
    assert settings["generation"]["top_k"] == 50
    assert "TopKLogitsWarper" in settings["generation"]["logits_warpers"]
    for group in settings["optimizer"]["param_groups"]:
        assert set(optimizer.defaults) <= set(group)
        # The configured rate, not the zero the warmup starts from.
        assert group["lr"] == 3.0e-4
    recorded_as = {"policy": "retention_policy"}
    for parameter in _constructor_parameters(ReplayBuffer):
        if parameter in ("pad_token_id", "seed"):  # the tokenizer's; per round
            continue
        assert recorded_as.get(parameter, parameter) in settings["positive_replay"]
    assert settings["positive_replay"]["similarity_threshold"] == 0.75
    assert settings["positive_replay"]["sampling_arguments"] == {
        "reward_prioritized": True,
        "replace": True,
    }
    assert settings["negative_replay"]["retention_policy"] == "fifo"
    assert settings["gradient_clipping"] == {"max_norm": 10.0, "norm_type": 2.0}
    assert settings["lr_schedule"]["num_warmup_steps"] == 2
    assert settings["synthesizability"]["invalid_score"] == 10.0
    assert settings["canonical_smiles"] == {
        "canonical": True,
        "isomericSmiles": False,
    }
    assert settings["tokenizer"]["vocab_size"] == 10
    assert settings["model_config"]["n_embd"] == 4


def test_the_hub_revision_is_read_from_the_cache(tmp_path: Path) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    repository = tmp_path / "models--org--name"
    (repository / "refs").mkdir(parents=True)
    (repository / "refs" / "main").write_text(commit)
    (repository / "snapshots" / commit).mkdir(parents=True)
    (repository / "snapshots" / commit / "config.json").write_text("{}")

    assert _cached_revision("org/name", str(tmp_path), "config.json") == commit
    assert _cached_revision("org/other", str(tmp_path), "config.json") is None


# -- Recording ------------------------------------------------------------------


class _Described:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings

    def get_resolved_settings(self) -> dict[str, Any]:
        return self.settings


def test_the_recorder_logs_once_and_then_only_changes() -> None:
    logger, run_writer = MagicMock(), MagicMock()
    recorder = ResolvedSettingsRecorder(logger, run_writer)
    component = _Described({"a": 1, "bound": float("inf")})

    recorder.record("surrogate", component, round_index=1)
    recorder.record("surrogate", component, round_index=2)
    component.settings = {"a": 2, "bound": float("inf")}
    recorder.record("surrogate", component, round_index=3)

    assert [call.args[0] for call in logger.log_config.call_args_list] == [
        {"resolved_surrogate": {"a": 1, "bound": "inf"}},
        {"resolved_surrogate_changed_round_0003": {"a": 2}},
    ]
    assert run_writer.record_resolved_settings.call_count == 2


def test_a_failing_description_does_not_stop_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    component = MagicMock()
    component.get_resolved_settings.side_effect = RuntimeError("no")

    ResolvedSettingsRecorder(None, None).record("sampler", component, round_index=1)

    assert "resolved settings" in caplog.text


def test_the_run_writer_saves_resolved_settings(tmp_path: Path) -> None:
    from activelearning.monitoring.run_writer import JSONLinesRunWriter

    writer = JSONLinesRunWriter(tmp_path)
    writer.start_run({})

    writer.record_resolved_settings(
        component="sampler", round_index=1, settings={"top_k": 50}
    )

    path = (
        tmp_path / "artifacts/sampler/general/round_0001/resolved_settings.json"
    )
    assert json.loads(path.read_text()) == {
        "round_index": 1,
        "settings": {"top_k": 50},
    }


def test_the_loop_records_all_three_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through ``main``: each component's settings reach the logger."""
    from activelearning.acquisition.dummy_acquisition import DummyAcquisition
    from activelearning.sampler.sampler import Sampler
    from activelearning.surrogate.botorch_surrogate import BoTorchGPSurrogate

    config = tmp_path / "minimal.yaml"
    config.write_text(
        textwrap.dedent(
            """
            runtime: {device: cpu, precision: 64, seed: 1234}
            logger: {type: ConsoleLogger, project_name: record-test}
            dataset: {type: ListDataset}
            surrogate: {type: BoTorchGPSurrogate}
            acquisition: {type: DummyAcquisition}
            sampler:
              type: HypercubeSampler
              bounds: [[0.0, 1.0], [0.0, 1.0]]
              num_samples: 20
              fidelities: [1, 2]
            selector: {type: CostAwareSelector}
            oracle: {type: BraninOracle, fidelity_costs: {1: 0.01, 2: 0.1}}
            budget:
              available_budget: 0.1
              schedule: {type: constant, value: 0.05}
            """
        ),
        encoding="utf-8",
    )
    from activelearning.sampler.hypercube_sampler import HypercubeSampler

    original_sample = HypercubeSampler.sample

    def sample_and_report(self: Sampler, *args: Any, **kwargs: Any) -> Any:
        assert self.settings_listener is not None
        self.settings_listener()
        return original_sample(self, *args, **kwargs)

    monkeypatch.setattr(HypercubeSampler, "sample", sample_and_report)
    for cls in (BoTorchGPSurrogate, DummyAcquisition, HypercubeSampler):
        monkeypatch.setattr(
            cls,
            "get_resolved_settings",
            lambda self: {"marker": type(self).__name__},
            raising=False,
        )
    # The dummy acquisition is only updated once the surrogate is fitted, from
    # the second round on.
    logged: dict[str, Any] = {}

    class _CapturingLogger:
        def log_config(self, entry: dict[str, Any]) -> None:
            logged.update(entry)

        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

    with patch.object(sys, "argv", ["activelearning", str(config)]):
        with patch(
            "activelearning.logger.config.ConsoleLoggerConfig.build",
            return_value=_CapturingLogger(),
        ):
            main()

    assert logged["resolved_surrogate"] == {"marker": "BoTorchGPSurrogate"}
    assert logged["resolved_acquisition"] == {"marker": "DummyAcquisition"}
    assert logged["resolved_sampler"] == {"marker": "HypercubeSampler"}


# -- Unknown settings ------------------------------------------------------------


@pytest.mark.parametrize(
    ("override", "path"),
    [
        ("sampler.learning_rat=1e-3", "sampler.learning_rat"),
        ("sampler.reward_calibration.kk=3", "sampler.reward_calibration.kk"),
        ("surrogate.max_choleski_size=10", "surrogate.max_choleski_size"),
        ("acquisition.num_mv_sample=4", "acquisition.num_mv_sample"),
        ("diagnostics.max_pointz=5", "diagnostics.max_pointz"),
        ("dataset.path=elsewhere.csv", "dataset.path"),
        ("sampelr.n_samples=5", "sampelr"),
    ],
)
def test_a_misspelled_setting_stops_the_run(override: str, path: str) -> None:
    with pytest.raises(UnknownSettingError, match=path.replace(".", r"\.")):
        process_arguments([str(AL_CONFIG), override])


def test_leftovers_of_a_replaced_type_are_dropped_and_listed() -> None:
    dropped: list[str] = []

    raw_cfg, cfg, _, _ = process_arguments(
        [
            str(AL_CONFIG),
            "oracle={type: ConstantOracle, value: 0.0, fidelity_costs: {1: 1.0}}",
        ],
        dropped_settings=dropped,
    )

    assert cfg.oracle.type == "ConstantOracle"
    assert dropped and all(path.startswith("oracle.") for path in dropped)
    logged = OmegaConf.to_container(raw_cfg, resolve=True)["oracle"]
    assert set(logged) <= set(type(cfg.oracle).model_fields)


def test_a_typo_after_a_type_change_still_stops_the_run() -> None:
    with pytest.raises(UnknownSettingError, match=r"oracle\.valeu"):
        process_arguments(
            [
                str(AL_CONFIG),
                "oracle={type: ConstantOracle, value: 0.0, "
                "fidelity_costs: {1: 1.0}}",
                "oracle.valeu=1.0",
            ]
        )


def test_the_full_archive_switch_is_accepted() -> None:
    _, cfg, _, _ = process_arguments(
        [
            str(AL_CONFIG),
            str(FULL_ARCHIVE),
            "surrogate.training_subset="
            "{type: FullArchive, top_threshold: 0.5, max_size: 40000}",
        ]
    )

    assert cfg.surrogate.training_subset.type == "FullArchive"


def _checked_in_config_sets() -> list[tuple[str, ...]]:
    """Each config alone, and each overlay on the base it is written for."""
    root = REPOSITORY_ROOT / "config"
    sets = [(path,) for path in sorted(root.rglob("*.yaml"))]
    sets += [
        (root / "branin_benchmark/base.yaml", path)
        for path in sorted((root / "branin_benchmark").glob("*.yaml"))
        if path.name != "base.yaml"
    ]
    sets += [
        (AL_CONFIG, path) for path in sorted((root / "ampc/overrides").glob("*.yaml"))
    ]
    return [tuple(str(path) for path in paths) for paths in sets]


@pytest.mark.parametrize(
    "paths",
    _checked_in_config_sets(),
    ids=lambda paths: "+".join(Path(path).stem for path in paths),
)
def test_checked_in_configs_have_no_unknown_settings(paths: tuple[str, ...]) -> None:
    try:
        load_and_parse(list(paths), ActiveLearningConfig)
    except Exception as error:  # noqa: BLE001 - not a loadable AL config
        pytest.skip(f"does not load without the check: {type(error).__name__}")

    # It loads without the startup check, so the check must not stop it, whether
    # by finding an unknown setting or by failing itself.
    process_arguments(list(paths))


# -- The code that ran ------------------------------------------------------------


def _git(*arguments: str, cwd: Path) -> None:
    identity = ("user.name=test", "user.email=test@example.com", "commit.gpgsign=false")
    options = [part for setting in identity for part in ("-c", setting)]
    subprocess.run(
        ["git", *options, *arguments], cwd=cwd, check=True, capture_output=True
    )


def test_the_patch_holds_tracked_changes_and_untracked_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    (repository / "src").mkdir(parents=True)
    (repository / "scripts").mkdir()
    (repository / "analysis").mkdir()
    (repository / "src" / "tracked.py").write_text("before = 1\n")
    _git("init", "-q", cwd=repository)
    _git("add", "src/tracked.py", cwd=repository)
    _git("commit", "-q", "-m", "start", cwd=repository)
    (repository / "src" / "tracked.py").write_text("after = 2\n")
    (repository / "src" / "new_module.py").write_text("untracked_code = 3\n")
    (repository / "scripts" / "api_token.py").write_text("hidden = 'do-not-copy'\n")
    (repository / "src" / "huge.py").write_text("#" * (1024 * 1024 + 1))
    (repository / "analysis" / "scratch.py").write_text("elsewhere = 4\n")
    (repository / "src" / "notes.txt").write_text("not code\n")
    monkeypatch.chdir(repository)

    provenance = {**_git_working_tree_state(), **_untracked_code_files()}
    metadata = {"provenance": provenance}
    output = tmp_path / "output"
    _save_uncommitted_diff(
        metadata, cfg=SimpleNamespace(run_writer=SimpleNamespace(output_dir=output))
    )

    assert provenance["untracked_files_in_patch"] == ["src/new_module.py"]
    assert sorted(provenance["untracked_files_skipped"]) == [
        "scripts/api_token.py (its name suggests a secret)",
        "src/huge.py (over 1048576 bytes)",
    ]
    patch_text = (output / "uncommitted.patch").read_text()
    assert "+after = 2" in patch_text
    assert "+untracked_code = 3" in patch_text
    assert "do-not-copy" not in patch_text
    assert "elsewhere" not in patch_text
    validate_log_key("provenance/code/uncommitted_patch")


def test_a_code_directory_is_identified_by_its_python_files(tmp_path: Path) -> None:
    assert _directory_code_digest(tmp_path) == {}
    (tmp_path / "weights.bin").write_bytes(b"0" * 10)
    (tmp_path / "module.py").write_text("a = 1\n")
    first = _directory_code_digest(tmp_path)
    (tmp_path / "module.py").write_text("a = 2\n")
    second = _directory_code_digest(tmp_path)

    assert first["code_files"] == 1
    assert first["code_sha256"] != second["code_sha256"]
    record = _file_record(tmp_path)
    assert record["code_sha256"] == second["code_sha256"]
    assert record["md5"] is None
