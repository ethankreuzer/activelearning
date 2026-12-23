#!/usr/bin/env python3
"""Section 3.4: numbers behind "What drives log GIBBON".

Prints (1) the weighted Spearman correlation of log GIBBON with the predicted mean and with the latent
standard deviation (Table "tab:surr-gibbon-drivers"; on Validation the 15,000 sampled bulk molecules
each count 200,037 / 15,000 times), (2) the same correlations inside thirds of the predicted mean, and
(3) how many of the top-scoring molecules have a predicted mean below 0.1, next to the share in the
whole set. Run from the repo root:
  .venv/bin/python thesis/ch4-surrogate-model/4-1-gaussian-process/make_section_4_1_5_gibbon_drivers.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AMPC = Path("outputs/ampc")
SURR = {"ExactGP": ("exact_gp_sweep", "n20000_on_pinned"),
        "ELBO": ("variational_gp_sweep", "n20000_elbo_on_s10000"),
        "PLL": ("variational_gp_sweep", "n20000_pll_on_s10000")}
SETS = [("Validation", "ampc_val_screen_232k_acq"), ("Prior", "gp_molformer_set")]
N_BULK_FULL = 200_037  # bulk (block 0) molecules in the 230,887-molecule Validation set


def weighted_rank(x, w):
    o = np.argsort(x, kind="mergesort")
    xs, ws = x[o], w[o]
    cum = np.cumsum(ws)
    out = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        before = cum[i - 1] if i > 0 else 0.0
        out[i:j + 1] = before + (cum[j] - before) / 2  # tied values share their midrank
        i = j + 1
    r = np.empty(len(x))
    r[o] = out
    return r


def weighted_spearman(a, b, w):
    ra, rb = weighted_rank(a, w), weighted_rank(b, w)
    ra, rb = ra - (w * ra).sum() / w.sum(), rb - (w * rb).sum() / w.sum()
    return (w * ra * rb).sum() / np.sqrt((w * ra * ra).sum() * (w * rb * rb).sum())


def load(sweep, arm, name):
    return pd.read_csv(AMPC / sweep / arm / "eval" / f"{name}.csv",
                       usecols=["y", "mean", "std_latent", "score_gibbon_log", "block"]).dropna()


def main():
    print("(1) Weighted Spearman of log GIBBON with the mean and with the latent std")
    for key, (sweep, arm) in SURR.items():
        cells = []
        for ds, name in SETS:
            d = load(sweep, arm, name)
            w = np.ones(len(d))
            if ds == "Validation":
                bulk = (d.block == 0).to_numpy()
                w[bulk] = N_BULK_FULL / bulk.sum()
            g = d.score_gibbon_log.to_numpy()
            cells.append(f"{ds}: mean {weighted_spearman(g, d['mean'].to_numpy(), w):+.3f}, "
                         f"std {weighted_spearman(g, d.std_latent.to_numpy(), w):+.3f}")
        print(f"  {key:8s}", " | ".join(cells))
    print("(2) Spearman inside thirds of the predicted mean (unweighted)")
    for key, (sweep, arm) in SURR.items():
        for ds, name in SETS:
            d = load(sweep, arm, name)
            q = d["mean"].quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
            parts = []
            for lo, hi in zip(q[:-1], q[1:]):
                m = (d["mean"] >= lo) & (d["mean"] <= hi)
                parts.append(f"std {spearmanr(d.score_gibbon_log[m], d.std_latent[m])[0]:+.2f} "
                             f"mean {spearmanr(d.score_gibbon_log[m], d['mean'][m])[0]:+.2f}")
            print(f"  {key:8s} {ds:10s}", " | ".join(parts))
    print("(3) Share of molecules with predicted mean < 0.1, whole set against the top of the ranking")
    for key, (sweep, arm) in SURR.items():
        for ds, name in SETS:
            d = load(sweep, arm, name)
            g = d.score_gibbon_log
            parts = [f"all {(d['mean'] < 0.1).mean():.2f}"]
            for p in (0.01, 0.10, 0.25):
                t = d[g >= g.quantile(1 - p)]
                parts.append(f"top {p:.0%} {(t['mean'] < 0.1).mean():.2f}")
            print(f"  {key:8s} {ds:10s}", " | ".join(parts))


if __name__ == "__main__":
    main()
