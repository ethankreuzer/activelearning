"""Figure 4.2.4.1: kappa on the labelled screen, where the answer is known.

Rank the 230,887-molecule screen by the capped score `min(mean + kappa*SD, 6.32)` on pProp, ties
broken at random, take the top 25,000 and count true hits. This is the measurement kappa = 2 was
chosen on: it uses labels, and it uses the molecules the question is about, unlike the prior-set
overlap criterion it replaced. One panel per hit definition, one line per surrogate seed, plotted
as the percentage change against that seed's own kappa = 0 count so the two seeds are comparable
despite different baselines.

The y axes are NOT shared: the >= 5 panel spans about 3.5 points and the >= 3.5 panel about 6.5,
and forcing one scale would flatten the first into a line. Read the axis before comparing panels.

House style (section 4.1): no in-figure title and no statistics box, those live in the LaTeX
caption, so the font sizes here are true sizes. One colour, since both panels are the same
surrogate; the seeds are told apart by marker, both lines solid. The dashed vertical is the chosen
kappa = 2 and is left unlabelled -- the kappa = 0 baseline counts, the per-panel optimum and what
the dashed line marks all belong in the caption, and are printed by this script rather than drawn.

Usage: python plot_hits_vs_kappa.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists():
            sys.path.insert(0, str(_c))
        if (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import hit_rate_table, screen_predictions, top_weights  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
SURR = "#0072B2"                     # one surrogate, so one colour
KAPPA_CHOSEN = 2.0
KAPPAS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10])
SEEDS = [("seed0", "o", "seed 0"), ("seed1", "s", "seed 1")]
N_PICK = 25_000
THRESHOLDS = (5.0, 3.5)

grid, table = hit_rate_table()
peak = grid[np.argmax(table)]

curves = {}
for seed, _, _ in SEEDS:
    truth, mean, sd = screen_predictions(seed)
    for edge in THRESHOLDS:
        hit = truth >= edge
        counts = [top_weights(np.minimum(mean + k * sd, peak), N_PICK)[hit].sum() for k in KAPPAS]
        curves[(seed, edge)] = np.array(counts, dtype=float)
        pct = 100 * (counts - counts[0]) / counts[0]
        print(f"{seed} >= {edge}: kappa 0 = {counts[0]:,.0f}; best {KAPPAS[int(np.argmax(counts))]:g} "
              f"at {pct.max():+.2f}%; at kappa 2 {pct[KAPPAS == KAPPA_CHOSEN][0]:+.2f}%; "
              f"at kappa 10 {pct[-1]:+.2f}%")

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharex=True, layout="constrained")
    for ax, edge in zip(axes, THRESHOLDS):
        ax.axhline(0, color="#888888", lw=0.9, zorder=1)
        ax.axvline(KAPPA_CHOSEN, color="#888888", ls="--", lw=1.0, zorder=1)
        for seed, mark, label in SEEDS:
            c = curves[(seed, edge)]
            ax.plot(KAPPAS, 100 * (c - c[0]) / c[0], "-", color=SURR, lw=1.6, marker=mark,
                    ms=3.4, label=label, zorder=3)
        ax.set_xlim(0, 10)
        old.lab(ax, r"UCB weight $\kappa$", r"Hits at 25k vs $\kappa = 0$ (%)",
                f"true pProp $\\geq$ {edge:g}")
        ax.legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "hits_vs_kappa.png", dpi=400)
plt.close(fig)
print("wrote hits_vs_kappa.png")
