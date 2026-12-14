"""Diverse greedy picks plus equal random draws from bands of lower predicted pProp."""

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from activelearning.selector.config import SelectorConfig
from activelearning.selector.diverse_stratified_selector import (
    DiverseStratifiedSelector,
    _share_out,
)
from activelearning.utils.types import Candidate

_HEADS = ("c1ccccc1", "c1ccncc1", "C1CCNCC1", "c1ccsc1", "C1CCOC1", "c1cnc2ccccc2c1")
_LINKS = ("C(=O)N", "S(=O)(=O)N", "CO", "NC(=O)N", "CC", "C(=O)O")
POOL = [
    Candidate(x=Chem.CanonSmiles(f"{'C' * n}{link}{head}"))
    for n in range(1, 12)
    for link in _LINKS
    for head in _HEADS
]


class Predictions:
    """An acquisition whose score rises with a known predicted pProp."""

    def __init__(self, pprop):
        self.pprop = {c.x: p for c, p in zip(POOL, pprop, strict=True)}

    def predicted_pprop(self, candidates):
        return [self.pprop[c.x] for c in candidates]

    def score(self, candidates, cost_weighting=None):
        return [0.0 if np.isnan(p) else np.exp(p) for p in self.predicted_pprop(candidates)]


@pytest.fixture
def predictions():
    return Predictions(np.random.default_rng(0).uniform(0.0, 6.0, len(POOL)))


def _unit(candidates):
    return [1.0] * len(candidates)


def _select(selector, acquisition, docks=100, **kwargs):
    picked = selector(POOL, acquisition, _unit, float(docks), **kwargs)
    return picked, selector.drain_selection_scores()


def _similarity(a, b):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prints = [generator.GetFingerprint(Chem.MolFromSmiles(c.x)) for c in (a, b)]
    return DataStructs.TanimotoSimilarity(*prints)


def test_the_diverse_part_is_the_walk_down_the_ranking(predictions):
    selector = DiverseStratifiedSelector(similarity_limit=0.5)
    picked, scores = _select(selector, predictions)

    expected = []
    for candidate in sorted(POOL, key=lambda c: -predictions.pprop[c.x]):
        if all(_similarity(candidate, other) < 0.5 for other in expected):
            expected.append(candidate)
        if len(expected) == 70:
            break
    parts = scores.pool_columns["selection_part"]
    diverse = [POOL[i] for i in scores.selected_indices if parts[i] == "diverse"]
    assert diverse == expected == picked[: len(expected)]


def test_the_rest_is_split_equally_between_bands_below_the_cutoff(predictions):
    selector = DiverseStratifiedSelector(similarity_limit=0.9)
    picked, scores = _select(selector, predictions, docks=40)

    assert len(picked) == len({c.x for c in picked}) == 40
    assert picked == [POOL[i] for i in scores.selected_indices]
    pprop = scores.pool_columns["predicted_pprop"]
    chosen = {}
    for i in scores.selected_indices:
        chosen.setdefault(scores.pool_columns["selection_part"][i], []).append(pprop[i])
    assert {name: len(values) for name, values in chosen.items()} == {
        "diverse": 28, "pprop_1_to_2": 4, "pprop_2_to_3": 4, "pprop_3_to_cutoff": 4,
    }
    cutoff = min(chosen["diverse"])
    assert cutoff > 3
    assert all(1 <= p < 2 for p in chosen["pprop_1_to_2"])
    assert all(2 <= p < 3 for p in chosen["pprop_2_to_3"])
    assert all(3 <= p < cutoff for p in chosen["pprop_3_to_cutoff"])


def test_bands_above_the_cutoff_disappear(predictions):
    low = Predictions([p / 2 for p in predictions.pprop.values()])
    _, scores = _select(DiverseStratifiedSelector(similarity_limit=0.9), low, docks=40)
    assert set(scores.pool_columns["selection_part"]) == {
        "", "diverse", "pprop_1_to_2", "pprop_2_to_cutoff",
    }


def test_draws_repeat_for_a_continued_run_and_differ_between_rounds(predictions):
    first, _ = _select(DiverseStratifiedSelector(), predictions)
    again, _ = _select(DiverseStratifiedSelector(), predictions)
    assert first == again
    later, scores = _select(DiverseStratifiedSelector(), predictions, attempted=first)
    assert not {c.x for c in first} & {c.x for c in later}
    assert scores.pool_columns["selection_part"].count("already_queried") == 100


def test_unpredictable_molecules_are_never_picked(predictions):
    values = list(predictions.pprop.values())
    values[:200] = [float("nan")] * 200
    picked, _ = _select(DiverseStratifiedSelector(), Predictions(values), docks=len(POOL))
    assert {c.x for c in picked} == {c.x for c in POOL[200:]}


def test_docks_the_limit_and_bands_cannot_place_go_to_the_best_left(predictions):
    selector = DiverseStratifiedSelector(similarity_limit=0.1, band_edges=[5.9])
    picked, scores = _select(selector, predictions)
    assert len(picked) == 100
    parts = np.array(scores.pool_columns["selection_part"])
    pprop = np.array(scores.pool_columns["predicted_pprop"])
    assert pprop[parts == "fill"].min() > pprop[parts == ""].max()


def test_small_bands_hand_their_share_on():
    assert _share_out(30, [100, 100, 100]) == [10, 10, 10]
    assert _share_out(31, [100, 100, 100]) == [10, 10, 11]
    assert _share_out(30, [100, 100, 4]) == [13, 13, 4]
    assert _share_out(30, [5, 5]) == [5, 5]
    assert _share_out(30, []) == []


def test_bad_inputs_are_refused(predictions):
    selector = DiverseStratifiedSelector()
    with pytest.raises(ValueError, match="one positive cost"):
        selector(POOL, predictions, lambda c: list(range(1, len(c) + 1)), 10.0)
    with pytest.raises(TypeError, match="predicted_pprop"):
        selector(POOL, object(), _unit, 10.0)
    assert selector([], predictions, _unit, 10.0) == []


def test_the_config_builds_the_defaults():
    adapter = TypeAdapter(SelectorConfig)
    selector = adapter.validate_python({"type": "DiverseStratifiedSelector"}).build()
    assert (selector.diverse_fraction, selector.similarity_limit) == (0.7, 0.7)
    assert selector.band_edges == (1.0, 2.0, 3.0)
    for bad in ({"band_edges": [2, 1]}, {"similarity_limit": 0}, {"diverse_fraction": 1.1}):
        with pytest.raises(ValidationError):
            adapter.validate_python({"type": "DiverseStratifiedSelector", **bad})
