"""Paths and loaders shared by this chapter's figure scripts.

Each figure lives in the folder named for the outline subsection it belongs to, and is drawn by
the script beside it. This module holds only what more than one of them needs: the two repos'
roots, the hit-rate map, and the prior-set passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AL = Path("/home/mila/k/kreuzere/activelearning")
FT = Path("/home/mila/k/kreuzere/finetune_minimol")
CHAPTER = Path(__file__).resolve().parent

#: The two K-ladder roots, y scale and pProp scale.
Y_ROOT = AL / "outputs/ampc/k_ladder_minimol"
P_ROOT = AL / "outputs/ampc/k_ladder_minimol_pprop"
#: The carried-forward stage 2 config, both seeds.
GRID = FT / "outputs/surrogate_pprop_v1/stage2_v1/e7b59f31"
SCREEN = FT / "data/surrogate_v1/pprop/ampc_val_screen_232k_labelled.csv"

KS = [30, 100, 300, 1000]
#: Colours, matching thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/minimol-pprop/arms.py.
C_K0, C_K2 = "#4C72B0", "#DD8452"

sys.path.insert(0, str(AL / "src"))
sys.path.insert(0, str(AL / "scripts"))


def hit_rate_table(pki_threshold: float = 6.5) -> tuple[np.ndarray, np.ndarray]:
    """`(pProp grid, y)` for the hit-rate map `g`, as the surrogate and the reward use it."""
    from activelearning.applications.molecules.hit_rate import HitRateModel
    from activelearning.applications.molecules.mc_dropout_minimol import pprop_to_y_table

    params = json.loads((AL / "ampc_hitrate_fits/fitted_params.json").read_text())
    model = HitRateModel(params.get("ampc", params),
                         AL / "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df")
    return pprop_to_y_table(model, pki_threshold)


def rising_branch(grid: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The strictly increasing part of `g`: from its low plateau up to its peak."""
    from minimol_pprop_ucb_prior import rising_branch as _rising

    return _rising(grid, table)


def prior_passes() -> tuple[np.ndarray, np.ndarray]:
    """`(y passes, pProp passes)`, both `[100, 83811]`, over the GP-MoLFormer prior set."""
    y = np.load(Y_ROOT / "prior/prior_samples_T100.npy").astype(np.float64)
    pprop = np.load(P_ROOT / "prior/prior_pprop_samples_T100.npy").astype(np.float64)
    if y.shape != pprop.shape:
        raise ValueError(f"{y.shape} y passes against {pprop.shape} pProp passes.")
    return y, pprop


def pool_pprop_mean(kappa: int, k: int, seed: int = 42) -> np.ndarray:
    """One pProp arm's per-molecule mean over its 100 pool passes, rejections dropped."""
    path = (P_ROOT / f"kladder_minimol-pprop-ucb{kappa}-desalt_K{k}_s{seed}_steps5000"
            / "pool_pprop_samples_round_0001.npy")
    mean = np.nanmean(np.load(path), axis=0)
    return mean[~np.isnan(mean)]


def screen_predictions(seed: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(true pProp, predicted mean, predicted SD)` on the labelled screen, in file order.

    `predictions_screen.csv` is written in screen order, which is checked rather than assumed.
    """
    import pandas as pd

    truth = pd.read_csv(SCREEN)
    stored = pd.read_csv(GRID / seed / "predictions_screen.csv")
    if stored["smiles"].tolist() != truth["smiles"].tolist():
        raise ValueError(f"{seed}: predictions_screen.csv is not in screen order.")
    return (truth["pprop"].to_numpy(float), stored["mean"].to_numpy(float),
            np.sqrt(stored["variance"].to_numpy(float)))


def top_weights(score: np.ndarray, n: int) -> np.ndarray:
    """Each molecule's chance of being in the top `n` when ties are broken at random.

    The cap at the peak of `g` ties molecules, so at large kappa an ordinary sort would let file
    order decide the picks. Weights sum to `n`.
    """
    edge = np.partition(score, -n)[-n]
    above, tied = score > edge, score == edge
    weights = above.astype(float)
    weights[tied] = (n - above.sum()) / tied.sum()
    return weights


def save(fig, path: Path) -> None:
    """Write a figure beside its script and say so."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")
