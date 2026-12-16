"""Paths and style shared by the S3-GFN figures of sections 5.3 and 5.4 (and 5.1, 5.5 to come).

Every arm is smart47's, from outputs/ampc/k_ladder_minimol_det/. The figures are drawn at the
printed width with no in-figure title; captions live in the .tex.
"""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "outputs/ampc/k_ladder_minimol_det"
BLUE, GREEN, ORANGE, PINK = "#0072B2", "#009E73", "#E69F00", "#CC79A7"
INK, GREY, LIGHT = "#222222", "#666666", "#9A9A9A"
STYLE = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
         "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8,
         "axes.spines.top": False, "axes.spines.right": False}


def arm(k, seed, suffix=""):
    return ROOT / f"kladder_minimol-det-smart47-desalt_K{k}_s{seed}_steps5000{suffix}"


def generation(path):
    return json.loads((path / "generation_summary_round_0001.json").read_text())["generation"]


def pool_pprop(path):
    """Predicted pProp of every pool molecule: one deterministic pass."""
    values = np.load(path / "pool_pprop_samples_round_0001.npy").ravel()
    assert len(values) == 100_000 and np.isfinite(values).all()
    return values


def save(fig, name):
    """Write next to the script that drew it."""
    import __main__
    out = Path(__main__.__file__).resolve().parent / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)
