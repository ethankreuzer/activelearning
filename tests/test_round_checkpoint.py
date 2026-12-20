"""An interrupted run must end up where an uninterrupted one does, without repeating work."""

import json

import pytest

from activelearning.acquisition.dummy_acquisition import DummyAcquisition
from activelearning.active_learning import active_learning
from activelearning.budget.budget import Budget
from activelearning.dataset.list_dataset import ListDataset
from activelearning.monitoring.run_writer import JSONLinesRunWriter
from activelearning.oracle.constant_oracle import ConstantOracle
from activelearning.round_checkpoint import RoundCheckpoint
from activelearning.sampler.sampler import Sampler
from activelearning.selector.cost_aware_selector import CostAwareSelector
from activelearning.surrogate.dummy_mean_surrogate import DummyMeanSurrogate
from activelearning.utils.types import Candidate, Observation


class _Sampler(Sampler):
    """Proposes ten new molecules a round, numbered by the round."""

    def __init__(self):
        self.round_index, self.calls = 0, 0

    def sample(self, acquisition=None, observations=None, cost_fn=None):
        self.calls += 1
        self.round_index += 1
        return [Candidate(x=f"r{self.round_index}-{i}", fidelity=1) for i in range(10)]

    def get_resume_state(self):
        return {"round_index": self.round_index}

    def set_resume_state(self, state):
        self.round_index = state["round_index"]


class _Oracle(ConstantOracle):
    """Labels with the length of the name; one molecule in each query fails."""

    def __init__(self, die_at=None):
        super().__init__(value=0.0)
        self.queried, self.die_at = [], die_at

    def query(self, candidates):
        if self.die_at is not None and len(self.queried) >= self.die_at:
            raise KeyboardInterrupt
        self.queried.extend(c.x for c in candidates)
        return [
            Observation(x=c.x, y=float("nan") if c.x.endswith("-1") else float(len(c.x)),
                        fidelity=1)
            for c in candidates
        ]


class _Surrogate(DummyMeanSurrogate):
    """Remembers what each fit was given."""

    def __init__(self):
        super().__init__()
        self.fits = []

    def fit(self, observations):
        observations = list(observations)
        self.fits.append([(o.x, (o.metadata or {}).get("al_round")) for o in observations])
        super().fit(observations)


def _run(tmp_path, die_at=None, rounds=3, chunk=2, per_run=None):
    parts = {"sampler": _Sampler(), "oracle": _Oracle(die_at), "surrogate": _Surrogate()}
    dataset = ListDataset([Observation(x="start", y=1.0, fidelity=1)])

    def run():
        return active_learning(
            dataset=dataset,
            acquisition=DummyAcquisition(),
            selector=CostAwareSelector(),
            budget=Budget(12.0, lambda _: 4.0, max_rounds=rounds),
            run_writer=JSONLinesRunWriter(tmp_path / "run"),
            checkpoint=RoundCheckpoint(tmp_path / "checkpoint", chunk, per_run),
            **parts,
        )

    if die_at is None:
        parts["result"] = run()
    else:
        with pytest.raises(KeyboardInterrupt):
            run()
    return parts


def _history(tmp_path):
    lines = (tmp_path / "run" / "round_history.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


# Four molecules a round in chunks of two: between rounds, and in the middle of one.
@pytest.mark.parametrize("die_at", [0, 2, 4, 6, 10])
def test_a_continued_run_equals_an_uninterrupted_one(tmp_path, die_at):
    whole = _run(tmp_path / "whole")
    first = _run(tmp_path / "cut", die_at=die_at)
    second = _run(tmp_path / "cut")

    assert first["oracle"].queried + second["oracle"].queried == whole["oracle"].queried
    assert first["sampler"].calls + second["sampler"].calls == whole["sampler"].calls == 3
    assert second["surrogate"].fits[-1] == whole["surrogate"].fits[-1]
    assert second["result"][1:] == whole["result"][1:] == (12.0, 3)
    for key in ("round_index", "selected_candidates", "valid_observations", "cumulative_cost"):
        assert [r[key] for r in _history(tmp_path / "cut")] == [
            r[key] for r in _history(tmp_path / "whole")
        ]
    logs = [(tmp_path / n / "run" / "experiment_log.csv").read_text() for n in ("cut", "whole")]
    assert logs[0].replace("cut", "whole") == logs[1]


def test_a_finished_run_can_be_given_more_rounds(tmp_path):
    _run(tmp_path, rounds=1)
    more = _run(tmp_path, rounds=2)
    assert more["sampler"].calls == 1
    assert [r["round_index"] for r in _history(tmp_path)] == [1, 2]


def test_one_round_per_run_gives_the_same_result_as_one_long_run(tmp_path):
    whole = _run(tmp_path / "whole")
    calls = [_run(tmp_path / "cut", per_run=1)["sampler"].calls for _ in range(4)]

    assert calls == [1, 1, 1, 0]
    assert [r["round_index"] for r in _history(tmp_path / "cut")] == [1, 2, 3]
    for key in ("selected_candidates", "valid_observations", "cumulative_cost"):
        assert [r[key] for r in _history(tmp_path / "cut")] == [
            r[key] for r in _history(tmp_path / "whole")
        ]


def test_docked_molecules_carry_their_round(tmp_path):
    fits = _run(tmp_path)["surrogate"].fits
    assert fits[0] == [("start", None)]
    assert {number for _, number in fits[2]} == {None, 1, 2}


def test_the_directory_refuses_another_configuration(tmp_path):
    checkpoint = RoundCheckpoint(tmp_path)
    config = {"sampler": {"seed": 1}, "budget": {"max_rounds": 2}}
    checkpoint.claim(config)
    checkpoint.claim({**config, "budget": {"max_rounds": 10}})
    with pytest.raises(ValueError, match="sampler"):
        checkpoint.claim({**config, "sampler": {"seed": 2}})


def test_a_changed_chunk_size_is_refused_rather_than_misread(tmp_path):
    _run(tmp_path, die_at=2)
    with pytest.raises(ValueError, match="oracle_chunk_size"):
        _run(tmp_path, chunk=3)
