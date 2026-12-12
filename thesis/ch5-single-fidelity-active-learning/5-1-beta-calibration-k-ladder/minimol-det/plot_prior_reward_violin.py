"""Log reward of the three MiniMol models on the 83,811-molecule prior set, one violin each.

y = log g(predicted pProp), the natural log of the greedy score, before beta. A predicted pProp
of 0 or below scores exactly 0, whose log is only a placeholder (-73.2): those molecules are left
out of the violin body and their share is printed under it. Median, quartiles and 99th percentile
are over all molecules.
Usage: python plot_prior_reward_violin.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Not from arms.py, which stops when no ladder arm exists; this figure needs only the prior scores.
OUT = Path(__file__).resolve().parent
PRIOR = OUT.parents[3] / "outputs/ampc/k_ladder_minimol_det/prior"
COLOURS = {"smart47": "#4C72B0", "decent53": "#DD8452", "unique55": "#55A868"}  # as in arms.py
LOG_SCORE = "score_pprop_mean_log"

ZERO = -70  # logs below this are the log(0) placeholder

fig, ax = plt.subplots(figsize=(7.5, 5.2))
labels = []
for j, s in enumerate(COLOURS):
    v = pd.read_csv(PRIOR / s / "eval/gp_molformer_set.csv", usecols=[LOG_SCORE])[LOG_SCORE].to_numpy()
    zero = v < ZERO
    parts = ax.violinplot(v[~zero], positions=[j], widths=0.75, showextrema=False, points=400)
    for body in parts["bodies"]:
        body.set_facecolor(COLOURS[s]); body.set_edgecolor(COLOURS[s]); body.set_alpha(0.55)
    q1, med, q3, p99 = np.percentile(v, [25, 50, 75, 99])
    ax.vlines(j, q1, q3, color="k", lw=4, zorder=3, label="25th–75th percentile" if j == 0 else None)
    ax.scatter(j, med, color="white", edgecolor="k", s=45, zorder=4, label="median" if j == 0 else None)
    ax.scatter(j, p99, color="k", marker="^", s=40, zorder=4, label="99th percentile" if j == 0 else None)
    for value in (med, p99):
        ax.annotate(f"{value:.2f}", (j, value), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9)
    labels.append(f"MiniMol {s}\n{zero.mean():.1%} score 0 (not drawn)")
    print(s, "n", len(v), "zero", int(zero.sum()), "median", round(med, 3), "p99", round(p99, 3))
ax.set_xticks(range(len(COLOURS)), labels)
ax.set_xlim(-0.55, len(COLOURS) - 0.45)
ax.set_ylabel("log reward, ln g(predicted pProp), before beta")
ax.set_title("Log reward on the prior set (83,811 molecules)", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.335, 0.02), fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "prior_reward_violin.png", dpi=200)
print("wrote", OUT / "prior_reward_violin.png")
