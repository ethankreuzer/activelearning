"""What raising K actually buys: predicted affinity, or only predicted uncertainty?

UCB = mean + kappa * SD of the hit-rate y over dropout passes, so this separates which of the two the
policy moved. Each arm's pool was scored once with 100 passes by the same frozen surrogate that
trained it (scored_samples.csv), and so was the prior sample (eval/gp_molformer_set.csv, columns
mean, std_latent, std_total). The dashed line is the prior-sample median, the same for every kappa.
"latent" is the dropout SD; "total" adds one constant noise value fitted on the validation screen,
an approximation that enters no score. Column names gp_* are the run writer's, not a GP.
Panels: mean, SD, total SD. One marker per seed, line is the seed mean. Arms whose generation hit the
attempt cap wrote no pool and are absent.
Usage: python plot_pool_posterior_vs_K.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arms import EVAL_CSV, KS, SCORED, arm, ks_for, seeds_for, OUT, SURR, CLS_COL, CLS_NAME

# Pool column -> prior-sample column -> panel title.
PANELS = [
    ("gp_mean", "mean", "mean y  (higher = better predicted)"),
    ("gp_std", "std_latent", "dropout std of y"),
    ("gp_total_std", "std_total", "total std (dropout + constant noise)"),
]

def pool_median(s, k, sd, column):
    d = pd.read_csv(arm(s, k, sd) / SCORED, usecols=[column])
    return float(d[column].median())

prior = {s: pd.read_csv(EVAL_CSV[s], usecols=["mean", "std_latent", "std_total", "score_ucb_log"])
         for s in SURR}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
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

# Numbers behind the figure, as multiples of the prior sample's own spread in each quantity,
# so a shift in mean and a shift in std can be compared on one scale.
print("Pool median minus prior median, in units of the prior sample's standard deviation\n")
for s in SURR:
    pr = prior[s]
    print(f"=== {s}   (log UCB correlates r={pr['mean'].corr(pr['score_ucb_log']):.2f} with mean, "
          f"r={pr['std_total'].corr(pr['score_ucb_log']):.2f} with std_total, on the prior sample)")
    print(f"{'K':>6}{'n':>3}{'mean shift':>12}{'std shift':>11}")
    for k in ks_for(s):
        seeds = seeds_for(s, k, SCORED)
        if not seeds:
            continue
        cells = []
        for pool_col, prior_col in [("gp_mean", "mean"), ("gp_total_std", "std_total")]:
            shift = np.mean([pool_median(s, k, sd, pool_col) for sd in seeds]) - pr[prior_col].median()
            cells.append(shift / pr[prior_col].std())
        print(f"{k:>6}{len(seeds):>3}{cells[0]:>12.2f}{cells[1]:>11.2f}")
    print()
