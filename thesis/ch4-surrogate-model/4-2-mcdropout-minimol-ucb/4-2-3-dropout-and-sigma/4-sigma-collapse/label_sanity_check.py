"""Table 9.3: median per-molecule fall in MC-dropout sigma, retrained with and without new labels.

Run with finetune_minimol/.venv/bin/python. Writes label_sanity_check.csv beside this script.
"""
import csv
from pathlib import Path

import numpy as np

OUT = Path("/home/mila/k/kreuzere/finetune_minimol/outputs")
GRID = OUT / "surrogate_pprop_v1/stage2_v1/e7b59f31"

base = {s: np.load(GRID / f"seed{s}/samples_screen.npy").std(0, ddof=1) for s in (0, 1)}
table = []
for kappa in (0, 20):
    for seed in (0, 1):
        d = OUT / f"holdout_refit/kappa{kappa}_seed{seed}_split0"
        after = np.load(d / "model/samples_screen.npy").std(0, ddof=1)
        for group, name in (("added", "trained_rows"), ("not_added", "withheld_rows")):
            rows = np.load(d / f"{name}.npy")
            before = base[seed][rows]
            fall = lambda x: 100 * np.median(1 - x[rows] / before)
            table.append({"kappa": kappa, "seed": seed, "picks": group, "n": len(rows),
                          "fall_pct_without_new_labels": round(float(fall(base[1 - seed])), 2),
                          "fall_pct_with_new_labels": round(float(fall(after)), 2)})

with open(Path(__file__).with_name("label_sanity_check.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=table[0])
    w.writeheader()
    w.writerows(table)
for row in table:
    print(row)
