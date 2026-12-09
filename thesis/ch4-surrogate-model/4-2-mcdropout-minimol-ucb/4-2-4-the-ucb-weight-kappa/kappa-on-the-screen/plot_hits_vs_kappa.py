"""Figure 8.1: kappa on the labelled screen, where the answer is known.

Rank the 230,887-molecule screen by `min(mean + kappa * SD, peak of g)` on **pProp** (ties broken at random), take the top 25,000, count
true hits. This is the measurement kappa = 2 was chosen on: it uses labels, and it uses the
molecules the question is actually about -- unlike the prior-set overlap criterion it replaced.
Both surrogate seeds, both hit definitions.

Usage: python plot_hits_vs_kappa.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    if (_p / "chapter_common.py").exists() or (_p / "make_chapter_figures.py").exists():
        sys.path.insert(0, str(_p))
from chapter_common import hit_rate_table, save, screen_predictions, top_weights  # noqa: E402

KAPPAS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10])
SEEDS = ["seed0", "seed1"]
N_PICK = 25_000
THRESHOLDS = [(5.0, "#4C72B0"), (3.5, "#DD8452")]

grid, table = hit_rate_table()
peak = grid[np.argmax(table)]

curves = {}
for seed in SEEDS:
    truth, mean, sd = screen_predictions(seed)
    for edge, _ in THRESHOLDS:
        hit = truth >= edge
        counts = [top_weights(np.minimum(mean + k * sd, peak), N_PICK)[hit].sum() for k in KAPPAS]
        curves[(seed, edge)] = np.array(counts, dtype=float)
        print(f"{seed} >= {edge}: " +
              "  ".join(f"k{k:g} {c:,.0f}" for k, c in zip(KAPPAS, counts)))

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharex=True)
for ax, (edge, colour) in zip(axes, THRESHOLDS):
    for seed, style in zip(SEEDS, ["-o", "--s"]):
        c = curves[(seed, edge)]
        ax.plot(KAPPAS, 100 * (c - c[0]) / c[0], style, color=colour, ms=4, lw=1.6,
                alpha=1.0 if seed == "seed0" else 0.6, label=f"{seed}  (kappa 0: {c[0]:,.0f})")
    best = KAPPAS[int(np.argmax(curves[(SEEDS[0], edge)]))]
    ax.axvline(best, color="0.5", ls=":", lw=1.0)
    ax.axhline(0, color="0.3", lw=1.0)
    ax.axvline(2.0, color="#55A868", lw=1.2, alpha=0.6)
    ax.annotate(f"chosen kappa = 2   (best here: {best:g})", xy=(0.5, 0.97),
                xycoords="axes fraction", ha="center", va="top", fontsize=8, color="#3A7A4A")
    ax.set_xlabel("kappa")
    ax.set_ylabel(f"hits at 25k vs kappa = 0 (%)")
    ax.set_title(f"true pProp >= {edge}", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

fig.suptitle("Kappa on the labelled screen: a real optimum near 2-3, worth under 1% of hits, "
             "negative by 10", y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "hits_vs_kappa.png")
