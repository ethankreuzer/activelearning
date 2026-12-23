#!/usr/bin/env python3
"""True binding probability against predicted value for the three networks carried into active
learning (sweep dndcgj8s runs 53, 47, 55), in the format of fig3_2_2_predicted_vs_true.png.

Scored on the 59,226-molecule reporting half of the screen (screen_split_v1). y = g(predicted pProp).
Run from the activelearning directory:
  .venv/bin/python thesis/ch4-surrogate-model/4-2-neural-network/make_fig_nn_predicted_vs_true.py [--full]

--full scores the whole 230,887-molecule screen (the set the GPs are scored on in Figure
fig3_2_2) from predictions_screen_full.csv, written by finetune_minimol/src/predict_screen_deterministic.py
from the active-learning checkpoints, instead of the 59,226-molecule reporting half. Note that about
half of the full screen shares scaffolds with the networks' train set.
"""
import sys
FULL = "--full" in sys.argv
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_chapter_figures as old  # noqa: E402  (theme only)
from activelearning.applications.molecules.hit_rate import HitRateModel  # noqa: E402

plt = old.plt
NN_ROOT = Path.home() / "finetune_minimol/outputs/surrogate_pprop_v1/dndcgj8s"
AL_ROOT = Path.home() / "finetune_minimol/outputs/surrogate_pprop_v1/al_models"
SPLIT = Path.home() / "finetune_minimol/data/surrogate_v1/screen_split_v1"
CONFIGS = {"decent-sweep-53": "8f3eaa2d", "smart-sweep-47": "40cc41b5", "unique-sweep-55": "0d532538"}
LABELS = "data/ampc_val_screen_232k_labelled.csv"
BULK_MAX, HIT_MIN = 0.262, 0.525

labels = pd.read_csv(LABELS)
smiles = labels[next(c for c in labels.columns if c.lower().startswith("smile"))].to_numpy()
y_all = labels["y"].to_numpy(float)
val_idx, report_idx = np.load(SPLIT / "val_indices.npy"), np.load(SPLIT / "report_indices.npy")
union = np.sort(np.concatenate([val_idx, report_idx]))
in_report = np.isin(union, report_idx)
y = y_all if FULL else y_all[report_idx]

model = HitRateModel.from_files("ampc_hitrate_fits/fitted_params.json",
                                "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df", "ampc")
grid = np.linspace(-0.5, 14.0, 5001)
table = np.array([model.hit_rate_from_pprop(float(p), 6.5) for p in grid])
g = lambda p: np.interp(p, grid, table)

lim = (-0.05, 0.70)
with plt.rc_context({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), sharex=True, sharey=True, layout="constrained")
    for ax, (name, cfg) in zip(axes, CONFIGS.items()):
        if FULL:
            nn = pd.read_csv(AL_ROOT / cfg / "seed0" / "predictions_screen_full.csv")
            assert (nn["smiles"].to_numpy() == smiles).all()
            pred = g(nn["mean"].to_numpy(float))
        else:
            nn = pd.read_csv(NN_ROOT / cfg / "seed0" / "predictions_screen.csv")
            assert (nn["smiles"].to_numpy() == smiles[union]).all()
            pred = g(nn["mean"].to_numpy(float)[in_report])
        hb = ax.hexbin(pred, y, gridsize=70, extent=(*lim, *lim), mincnt=1, cmap="viridis",
                       norm=LogNorm(vmin=1, vmax=3000 if FULL else 800), linewidths=0.2)
        for t in (BULK_MAX, HIT_MIN):
            ax.axhline(t, color="#666666", lw=0.8, zorder=2)
        ax.plot(lim, lim, color="#CC3311", lw=1.0, ls="--", zorder=4)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        r2 = 1.0 - rmse ** 2 / float(np.var(y))
        rho = float(spearmanr(y, pred)[0])
        print(f"{name}: R2 {r2:.3f} RMSE {rmse:.3f} rho {rho:.3f}")
        ax.text(0.97, 0.03, f"$R^2$ {r2:.3f}\nRMSE {rmse:.3f}\nSpearman ρ {rho:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5,
                bbox=dict(fc="white", ec="#CCCCCC", lw=0.6, boxstyle="round,pad=0.2"), zorder=5)
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0.0, 0.2, 0.4, 0.6]); ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax.set_title(name)
        ax.set_xlabel("Predicted value")
    axes[0].set_ylabel("True binding probability y")
    for t, text in ((BULK_MAX, "pProp ≥ 3.5"), (HIT_MIN, "pProp ≥ 5")):
        axes[0].text(-0.035, t + 0.008, text, fontsize=6.5, color="#222222", va="bottom", zorder=5,
                     bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    fig.colorbar(hb, ax=axes, shrink=0.8, pad=0.015, extend="max").set_label("Number of molecules")
    out = HERE / ("fig_nn_predicted_vs_true_full.png" if FULL else "fig_nn_predicted_vs_true.png")
    fig.savefig(out, dpi=400)
print("wrote", out)
