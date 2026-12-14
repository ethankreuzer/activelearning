"""Tests for the parts of the MiniMol refit that need no GPU and no checkpoint."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from activelearning.applications.molecules import minimol_refit as fit
from activelearning.applications.molecules import minimol_refit_data as data

CONFIGS = sorted(Path("config/ampc/minimol_refit").glob("*.yaml"))


def _pprop(n: int = 20_000) -> np.ndarray:
    return np.random.default_rng(0).gamma(3.0, 0.5, n)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configs_load(path):
    hp = fit.RefitHyperparameters(**yaml.safe_load(path.read_text()))
    assert hp.patience == 10 and hp.docked_val_weight == 3


def test_there_are_three_configs():
    assert [p.stem for p in CONFIGS] == ["decent53", "smart47", "unique55"]


def test_batches_show_the_tail_r_tail_times_and_never_repeat_a_molecule():
    pprop, epochs = _pprop(), 10
    sampler = fit.RateBatches(pprop, 1024, 5.0, seed=1)
    counts = np.zeros(len(pprop))
    for _ in range(epochs):
        for batch in sampler:
            assert len(batch) <= 1024
            assert len(set(batch)) == len(batch)
            counts[batch] += 1
    tail = pprop >= data.TAIL_EDGE
    assert counts[tail].mean() / epochs == pytest.approx(5.0, rel=0.01)
    assert counts[~tail].mean() / epochs == pytest.approx(1.0, rel=0.01)


def test_batches_refuse_a_rate_that_would_repeat_a_molecule():
    with pytest.raises(ValueError, match="r_tail"):
        fit.RateBatches(_pprop(), 20_000, 50.0)


def test_r_tail_falls_as_the_tail_fills_and_stops_at_one():
    base = np.r_[np.ones(900), np.full(100, 4.0)]
    assert data.scaled_r_tail(18.0, base, base) == pytest.approx(18.0)
    doubled = np.r_[base, np.full(100, 4.0)]
    assert data.scaled_r_tail(18.0, base, doubled) == pytest.approx(9.0)
    assert data.scaled_r_tail(18.0, base, np.r_[base, np.full(9_000, 4.0)]) == 1.0


def test_holdout_takes_every_band_in_proportion():
    pprop = _pprop()
    mask = data.stratified_holdout(pprop, 0.05, seed=3)
    assert mask.sum() == pytest.approx(0.05 * len(pprop), abs=1)
    bands = data.band_of(pprop)
    for band in np.unique(bands):
        assert abs(mask[bands == band].sum() - 0.05 * (bands == band).sum()) <= 1


def test_select_rows_counts_each_reason():
    frame = pd.DataFrame({
        "smiles": ["CCO", "OCC", "CCC", "CCN", "c1ccccc1", "not a molecule", "CCCl"],
        "pprop": [1.0, 2.0, 1.0, 1.0, 1.0, 1.0, np.nan],
    })
    kept, dropped = data.select_rows(frame, trained={"CCC"}, unseen={"CCN"})
    assert kept["smiles"].tolist() == ["CCO", "c1ccccc1"]
    assert dropped == {
        "no_pprop": 1, "unreadable": 1, "repeated": 1,
        "already_in_training": 1, "in_val_or_report": 1,
    }


def test_pairs_keep_their_mix_and_never_pair_a_molecule_with_itself():
    is_tail = torch.arange(1000) < 60
    i, j = fit._sample_pairs(is_tail, 10_000, 0.2, torch.Generator().manual_seed(0))
    assert (i != j).all()
    assert int((is_tail[i] & is_tail[j]).sum()) == 2000
    assert int((~is_tail[i] & ~is_tail[j]).sum()) == 4000


def test_pairs_of_a_batch_without_a_tail_are_all_bulk():
    i, j = fit._sample_pairs(torch.zeros(50, dtype=torch.bool), 100, 0.2, torch.Generator())
    assert len(i) == len(j) == 100


def test_learning_rates_freeze_the_trunk_then_anneal_both():
    hp = fit.RefitHyperparameters(**yaml.safe_load(CONFIGS[0].read_text()))  # decent53
    scale = (4096 / 12288) ** 0.5
    assert fit._learning_rates(1, hp) == pytest.approx((0.0, hp.base_head * scale))
    assert fit._learning_rates(5, hp) == pytest.approx((0.0, hp.eta_min))
    assert fit._learning_rates(6, hp) == pytest.approx(
        (hp.base_trunk * scale, hp.base_head * scale))
    assert fit._learning_rates(45, hp) == pytest.approx((hp.eta_min, hp.eta_min))


def test_the_objective_charges_bias_that_ranking_cannot_see():
    true = _pprop()
    perfect = fit.selection_scores(true, true)
    shifted = fit.selection_scores(true, true + 0.3)
    assert perfect["objective"] == pytest.approx(np.sort(true)[-5000:].mean())
    assert shifted["top5000_mean_pprop"] == pytest.approx(perfect["top5000_mean_pprop"])
    assert shifted["objective"] == pytest.approx(perfect["objective"] - 0.3)


def test_a_finished_refit_is_returned_without_training_unless_it_was_another_one(tmp_path):
    hp = fit.RefitHyperparameters(**yaml.safe_load(CONFIGS[0].read_text()))
    meta = {"seed": 7, "hyperparameters": hp.model_dump(), "docked_rounds": []}
    (tmp_path / "final.pt").touch()
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    nowhere = dict(data_dir="nowhere", cache_dir="nowhere", package_path="nowhere")
    assert fit.refit(hp, tmp_path, seed=7, **nowhere) == meta
    with pytest.raises(ValueError, match="other settings"):
        fit.refit(hp, tmp_path, seed=8, **nowhere)


def test_max_pool_matches_torch_scatter_and_gives_a_tie_to_one_node():
    torch_scatter = pytest.importorskip("torch_scatter")
    batch = torch.arange(40).repeat_interleave(torch.randint(1, 30, (40,)))
    ours = torch.randn(len(batch), 8, requires_grad=True)
    theirs = ours.detach().clone().requires_grad_()
    weight = torch.randn(40, 8)
    pooled = fit._max_pool(ours, batch)
    expected = torch_scatter.scatter_max(theirs, batch, dim=0)[0]
    (pooled * weight).sum().backward()
    (expected * weight).sum().backward()
    assert torch.equal(pooled, expected) and torch.equal(ours.grad, theirs.grad)

    tied = torch.ones(5, 1, requires_grad=True)
    fit._max_pool(tied, torch.zeros(5, dtype=torch.long)).sum().backward()
    assert sorted(tied.grad.flatten().tolist()) == [0, 0, 0, 0, 1]
