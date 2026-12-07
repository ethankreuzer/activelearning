"""Thesis table tab:surr-gibbon-drivers: stored log GIBBON ranking vs mean-only and latent-std-only.

Run from the activelearning directory:  .venv/bin/python analyze_gibbon_drivers/compare_rankings.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RUNS = {
    "ExactGP": "exact_gp_sweep/n20000_on_pinned",
    "PLL": "variational_gp_sweep/n20000_pll_on_s10000",
    "ELBO": "variational_gp_sweep/n20000_elbo_on_s10000",
}


def top100(values):
    return set(np.argsort(-values)[:100])


for name, run in RUNS.items():
    frame = pd.read_csv(f"outputs/ampc/{run}/eval/ampc_val_screen_232k_acq.csv")
    score = frame["score_gibbon_log"].to_numpy()
    for column in ("mean", "std_latent"):
        values = frame[column].to_numpy()
        overlap = len(top100(score) & top100(values)) / 100
        rho = spearmanr(score, values).correlation
        print(f"{name:8s} {column:10s} top-100 overlap {overlap:.2f}  Spearman {rho:.3f}")
