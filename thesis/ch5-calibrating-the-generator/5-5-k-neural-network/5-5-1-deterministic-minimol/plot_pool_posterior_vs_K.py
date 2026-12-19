"""What raising K buys in predicted affinity: the pool's median prediction, by K.

The GP version of this figure has three panels: posterior mean, latent std and total std. One
deterministic pass has no spread, so the two std panels would be a constant and are replaced by
the prediction on the network's own scale, pProp. Each arm's pool was scored once by the surrogate
that trained it (scored_samples.csv, pool_pprop_samples_round_0001.npy), and so was the prior
sample (eval/gp_molformer_set.csv). The dashed line is that model's prior-sample median.
Panels: y (hit rate), pProp. One marker per seed, line is the seed mean. Arms whose generation hit
the attempt cap wrote no pool and are absent.
Usage: python plot_pool_posterior_vs_K.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arms import EVAL_CSV, KS, SCORED, arm, ks_for, seeds_for, OUT, SURR, CLS_COL, CLS_NAME

PPROP = "pool_pprop_samples_round_0001.npy"  # [1, N] for a deterministic surrogate
# Pool quantity -> prior-sample column -> panel title.
PANELS = [("gp_mean", "mean", "predicted y (higher = better)"),
          ("pprop", "pprop_mean", "predicted pProp (higher = better)")]

def pool_median(s, k, sd, column):
    if column == "pprop":
        return float(np.nanmedian(np.load(arm(s, k, sd) / PPROP)))
    return float(pd.read_csv(arm(s, k, sd) / SCORED, usecols=[column])[column].median())

prior = {s: pd.read_csv(EVAL_CSV[s], usecols=["mean", "pprop_mean"]) for s in SURR}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, (pool_col, prior_col, title) in zip(axes, PANELS):
    for s in SURR:
        xs, ys, ks, means = [], [], [], []
        for k in ks_for(s):
            seeds = seeds_for(s, k, SCORED)
            if not seeds:
                continue
            vals = [pool_median(s, k, sd, pool_col) for sd in seeds]
            xs += [k] * len(vals); ys += vals
            ks.append(k); means.append(float(np.mean(vals)))
        ax.scatter(xs, ys, s=22, color=CLS_COL[s], alpha=0.6, zorder=3)
        ax.plot(ks, means, color=CLS_COL[s], lw=1.8, label=CLS_NAME[s])
        ax.axhline(prior[s][prior_col].median(), color=CLS_COL[s], ls="--", lw=1.0, alpha=0.7)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS, rotation=90, fontsize=8); ax.minorticks_off()
    ax.set_xlabel("K"); ax.set_title(title, fontsize=9); ax.grid(alpha=0.3)
axes[0].set_ylabel("median over the 100k pool")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("What the pool gained over the prior, by K  (dashed: that surrogate's prior-sample median; "
             "markers: seeds)")
fig.tight_layout()
fig.savefig(OUT / "pool_posterior_vs_K.png", dpi=150)

# Numbers behind the figure, in units of the prior sample's own spread, as for the GP arms.
print("Pool median minus prior median, in units of the prior sample's standard deviation\n")
for s in SURR:
    print(f"=== {s}\n{'K':>6}{'n':>3}{'y shift':>10}{'pProp shift':>13}")
    for k in ks_for(s):
        seeds = seeds_for(s, k, SCORED)
        if not seeds:
            continue
        cells = [(np.mean([pool_median(s, k, sd, a) for sd in seeds]) - prior[s][b].median())
                 / prior[s][b].std() for a, b, _ in PANELS]
        print(f"{k:>6}{len(seeds):>3}{cells[0]:>10.2f}{cells[1]:>13.2f}")
