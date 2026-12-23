"""Validation fit of the three plain (single-pass) MiniMol networks of sweep dndcgj8s against the
three GPs, all on the y scale. y = g(predicted pProp).

Run from the activelearning directory:  .venv/bin/python analyze_surrogate_fit/compare_fit.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from activelearning.applications.molecules.hit_rate import HitRateModel

NN_ROOT = Path.home() / "finetune_minimol/outputs/surrogate_pprop_v1/dndcgj8s"
CONFIGS = {"decent-sweep-53": "8f3eaa2d", "smart-sweep-47": "40cc41b5", "unique-sweep-55": "0d532538"}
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

# The networks of sweep dndcgj8s were scored on the train-disjoint part of the screen only, split
# into a selection half (val, 50,000) and a reporting half (report, 59,226). All models are
# compared on the reporting half; predictions_screen.csv holds val + report in sorted index order.
SPLIT = Path.home() / "finetune_minimol/data/surrogate_v1/screen_split_v1"
val_idx = np.load(SPLIT / "val_indices.npy")
report_idx = np.load(SPLIT / "report_indices.npy")
union = np.sort(np.concatenate([val_idx, report_idx]))
in_report = np.isin(union, report_idx)

full = {}
for name, run in GPS.items():
    frame = pd.read_csv(f"outputs/ampc/{run}/eval/ampc_val_screen_232k.csv")
    assert (frame["SMILES"].to_numpy() == labels[smiles_col].to_numpy()).all()
    full[name] = frame["mean"].to_numpy(float)[report_idx]
for name, cfg in CONFIGS.items():
    nn = pd.read_csv(NN_ROOT / cfg / "seed0" / "predictions_screen.csv")
    assert (nn["smiles"].to_numpy() == labels[smiles_col].to_numpy()[union]).all()
    full[name] = g(nn["mean"].to_numpy(float)[in_report])
predictions = full
y = y[report_idx]
pprop = pprop[report_idx]
print("report rows", len(y))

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
print("hits n =", hit.sum(), " bulk share of report =", 1 - enriched.mean())
