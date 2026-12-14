"""The surrogate side of the per-round refit: what is trained on, when, and from which files."""

from pathlib import Path

import pytest
import torch
from pydantic import TypeAdapter

from activelearning.applications.molecules import refit_minimol_surrogate as module
from activelearning.surrogate.config import SurrogateConfig
from activelearning.utils.types import Observation

HP = "config/ampc/minimol_refit/smart47.yaml"


def _build(tmp_path, **kwargs):
    return module.RefitMiniMolSurrogate(
        hyperparameters_path=HP, refit_dir=tmp_path, data_dir="data", cache_dir="cache",
        package_path=".", hitrate_params="p.json", score_pprop_table="t.df", **kwargs,
    )


def _docked(smiles, number, pprop=1.0):
    return Observation(x=smiles, y=0.1, fidelity=1,
                       metadata={"al_round": number, "dock3_pprop": pprop})


@pytest.fixture
def calls(monkeypatch):
    """Record what would run in the child process, and load nothing."""
    made = []

    def record(function, *args, **kwargs):
        made.append((function.__name__, args, kwargs))
        return {
            "train_rows": 7, "r_tail_used": 2.0, "epochs_trained": 3, "peak_gpu_gb": 1.0,
            "best": {"epoch": 2, "val_objective": 4.0}, "docked_holdout": None,
            "docked_rounds": [],
        }

    monkeypatch.setattr(module, "_in_own_process", record)
    monkeypatch.setattr(module.RefitMiniMolSurrogate, "_load", lambda self: None)
    monkeypatch.setattr(module.RefitMiniMolSurrogate, "_validation_rmse", lambda self: 0.1)
    return made


def test_the_first_round_trains_on_the_base_set_alone(tmp_path, calls):
    surrogate = _build(tmp_path)
    surrogate.fit([Observation(x="C", y=0.1, fidelity=1)])
    (name, args, kwargs), = calls
    assert name == "refit" and args[1] == tmp_path / "model_0000" and kwargs["docked"] == []
    assert surrogate.state_path == tmp_path / "model_0000" / "final.pt"


def test_later_rounds_train_on_every_docked_round(tmp_path, calls):
    surrogate = _build(tmp_path)
    surrogate.fit([Observation(x="C", y=0.1, fidelity=1), _docked("CC", 1), _docked("CO", 2, 3.0)])
    assert [c[0] for c in calls] == ["prepare_round", "prepare_round", "refit"]
    assert calls[1][1][:2] == (["CO"], [3.0])
    assert calls[1][2]["earlier"] == [tmp_path / "docked_0001"]
    assert calls[2][2]["docked"] == [tmp_path / "docked_0001", tmp_path / "docked_0002"]
    assert calls[2][1][1] == tmp_path / "model_0002"
    metrics, _ = surrogate.drain_round_diagnostics(include_figures=False, max_points=1)
    assert metrics["surrogate/minimol_refit/val_objective"] == 4.0


def _checkpoint(tmp_path, **changes):
    args = module.RefitHyperparameters(
        **module.yaml.safe_load(Path(HP).read_text())).model_dump()
    args["hidden_dim"] = args["head_width"]
    torch.save({"args": args | changes}, tmp_path / "start.pt")
    return tmp_path / "start.pt"


def test_a_starting_checkpoint_is_used_until_something_is_docked(tmp_path, calls):
    start = _checkpoint(tmp_path)
    surrogate = _build(tmp_path, initial_state_path=start)
    surrogate.fit([])
    assert not calls and surrogate.state_path == start
    surrogate.fit([_docked("CC", 1)])
    assert surrogate.state_path == tmp_path / "model_0001" / "final.pt"


def test_a_starting_checkpoint_of_another_configuration_is_refused(tmp_path, calls):
    start = _checkpoint(tmp_path, r_tail=3.0)
    with pytest.raises(ValueError, match="r_tail"):
        _build(tmp_path, initial_state_path=start).fit([])


def test_an_oracle_without_pprop_is_refused(tmp_path, calls):
    with pytest.raises(ValueError, match="dock3_pprop"):
        _build(tmp_path).fit([Observation(x="C", y=0.1, metadata={"al_round": 1})])


def test_the_child_process_returns_results_and_raises_errors():
    assert module._in_own_process(len, [1, 2]) == 2
    with pytest.raises(ValueError):
        module._in_own_process(int, "x")


def test_the_config_builds(tmp_path):
    config = TypeAdapter(SurrogateConfig).validate_python(dict(
        type="RefitMiniMolSurrogate", hyperparameters_path=HP, refit_dir=str(tmp_path),
        data_dir="data", cache_dir="cache", package_path=".", hitrate_params="p.json",
        score_pprop_table="t.df"))
    assert isinstance(config.build(), module.RefitMiniMolSurrogate)


def test_the_noise_is_the_models_own_validation_error_unless_given(tmp_path, calls):
    estimated, given = _build(tmp_path), _build(tmp_path, noise_std=0.5)
    for surrogate in (estimated, given):
        surrogate.fit([])
    assert (estimated.noise_std, given.noise_std) == (0.1, 0.5)


def test_validation_error_is_measured_on_y(tmp_path, monkeypatch):
    (tmp_path / "val.csv").write_text("smiles,pprop\nC,1.0\nCC,3.0\n")
    surrogate = _build(tmp_path)
    surrogate.data_dir = tmp_path
    monkeypatch.setattr(surrogate, "sample_pprop", lambda s, n: module.np.array([[2.0, 3.0]]))
    monkeypatch.setattr(surrogate, "to_y_double", lambda p: p / 10)
    assert surrogate._validation_rmse() == pytest.approx((0.1**2 / 2) ** 0.5)
