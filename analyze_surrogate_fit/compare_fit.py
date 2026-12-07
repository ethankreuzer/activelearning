"""Validation fit of the MC-dropout MiniMol network against the three GPs, all on the y scale.

The network predicts pProp; y = g(pProp) is applied once to its T = 100 mean. The mean of g over
the passes is printed too, as a check that the choice does not drive the result.

Run from the activelearning directory:  .venv/bin/python analyze_surrogate_fit/compare_fit.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from activelearning.applications.molecules.hit_rate import HitRateModel

NN_DIR = Path.home() / "finetune_minimol/outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed0"
LABELS = "data/ampc_val_screen_232k_labelled.csv"
PPROP_LABELS = Path.home() / "finetune_minimol/data/surrogate_v1/pprop/ampc_val_screen_232k_labelled.csv"
GPS = {
    "ExactGP": "exact_gp_sweep/n20000_on_pinned",
    "PLL": "variational_gp_sweep/n20000_pll_on_s10000",
    "ELBO": "variational_gp_sweep/n20000_elbo_on_s10000",
}

labels = pd.read_csv(LABELS)
smiles_col = next(c for c in labels.columns if c.lower().startswith("smile"))
y = labels["y"].to_numpy(float)
pprop_labels = pd.read_csv(PPROP_LABELS)
assert (pprop_labels["smiles"].to_numpy() == labels[smiles_col].to_numpy()).all()
pprop = pprop_labels["pprop"].to_numpy(float)

model = HitRateModel.from_files(
    "ampc_hitrate_fits/fitted_params.json",
    "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df",
    "ampc",
)
grid = np.linspace(-0.5, max(12.0, pprop.max() + 1), 5001)
table = np.array([model.hit_rate_from_pprop(float(p), 6.5) for p in grid])
g = lambda p: np.interp(p, grid, table)
print("check max|g(true pProp) - y| =", np.abs(g(pprop) - y).max())

nn = pd.read_csv(NN_DIR / "predictions_screen.csv")
assert (nn["smiles"].to_numpy() == labels[smiles_col].to_numpy()).all()
predictions = {}
for name, run in GPS.items():
    frame = pd.read_csv(f"outputs/ampc/{run}/eval/ampc_val_screen_232k.csv")
    assert (frame["SMILES"].to_numpy() == labels[smiles_col].to_numpy()).all()
    predictions[name] = frame["mean"].to_numpy(float)
predictions["MiniMol MC dropout"] = g(nn["mean"].to_numpy(float))
samples = np.load(NN_DIR / "samples_screen.npy", mmap_mode="r")
axis = 0 if samples.shape[1] == len(y) else 1
predictions["MiniMol (mean of g)"] = np.concatenate(
    [g(np.asarray(chunk)).mean(axis=axis) for chunk in np.array_split(samples, 20, axis=1 - axis)]
)

hit = pprop >= 5
enriched = pprop >= 3.5
top_bin = (y >= 0.5)
for name, pred in predictions.items():
    error = pred - y
    ranks = rankdata(pred)
    n_pos = enriched.sum()
    auc = (ranks[enriched].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos))
    top = np.argsort(-pred)[: hit.sum()]
    print(
        f"{name:20s} RMSE {np.sqrt(np.mean(error**2)):.4f}  RMSE(enriched+hits) {np.sqrt(np.mean(error[enriched]**2)):.4f}  R2 {1 - np.mean(error**2) / y.var():.3f}  "
        f"Pearson {pearsonr(pred, y)[0]:.3f}  Spearman {spearmanr(pred, y)[0]:.3f}  AUC {auc:.3f}  "
        f"hits-in-topN {hit[top].mean():.3f}  bias(y>=0.5) {error[top_bin].mean():+.3f}  max {pred.max():.2f}"
    )
print("enriched+hits n =", enriched.sum())
