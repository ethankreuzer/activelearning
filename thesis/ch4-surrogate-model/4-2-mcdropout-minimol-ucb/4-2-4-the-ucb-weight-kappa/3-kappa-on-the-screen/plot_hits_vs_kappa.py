"""Figure 4.2.4.1: what kappa is worth at a fixed docking budget, against the size of the pool.

Rank a pool by the capped score `min(mean + kappa*SD, 6.32)` on pProp, ties broken at random,
dock the top 50,000 and count true hits. The axis is the EXTRA hits over greedy, in molecules:
hits at this kappa minus hits at kappa = 0 for the same pool. Seeds averaged.

Why pool size is the second variable. The active-learning rounds dock a fixed 50,000 molecules
from a GFlowNet-generated pool whose size is a design choice, so what kappa is worth is not a
single number: if nearly the whole pool is docked the ranking decides almost nothing and no
acquisition rule can help, and kappa only has room when the pool is several times the budget. An
earlier version of this figure varied the budget on the whole screen instead, which conflated the
two and quoted a gain of 129 molecules that only holds at one geometry.

The pools are random subsamples of the 230,887-molecule labelled screen, so composition is held
fixed and size is the only thing that varies; subsampled pools are averaged over REPS draws. The
screen is itself an enriched, greedily selected set, so it under-represents the uncertain regions
kappa exists to exploit -- these counts are a floor, and the limitation belongs in the text.

House style (section 4.1): no in-figure title and no statistics box, those live in the LaTeX
caption, so the font sizes here are true sizes. One hue, since every line is the same surrogate;
pool size is ordinal and is carried by lightness and by marker, all lines solid. The dashed
vertical is the chosen kappa = 2, left unlabelled for the caption. The y limits clip the large-
kappa collapses, whose values the caption gives.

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
KAPPA_CHOSEN = 2.0
KAPPAS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10])
SEEDS = ("seed0", "seed1")
THRESHOLDS = (5.0, 3.5)
N_DOCK = 50_000
REPS = 3
SEED_RNG = 0
# One hue (the surrogate), lightness ordered by pool size.
POOLS = ((60_000, "#BBD8EC", "^", "60k pool"),
         (100_000, "#6BAAD2", "s", "100k pool"),
         (150_000, "#2E7BAC", "D", "150k pool"),
         (None, "#00405E", "o", "231k pool (all)"))

grid, table = hit_rate_table()
peak = grid[np.argmax(table)]
pred = {s: screen_predictions(s) for s in SEEDS}
M = len(pred[SEEDS[0]][0])
rng = np.random.default_rng(SEED_RNG)


def extra_hits(idx, edge):
    """Mean over seeds of (hits at each kappa) - (hits at kappa = 0), for one pool."""
    per_seed = []
    for seed in SEEDS:
        truth, mean, sd = (a[idx] for a in pred[seed])
        hit = truth >= edge
        counts = np.array([top_weights(np.minimum(mean + k * sd, peak), N_DOCK)[hit].sum()
                           for k in KAPPAS])
        per_seed.append(counts)
    counts = np.mean(per_seed, axis=0)
    return counts[0], counts - counts[0]


with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharex=True, layout="constrained")
    for ax, edge in zip(axes, THRESHOLDS):
        ax.axhline(0, color="#888888", lw=0.9, zorder=1)
        ax.axvline(KAPPA_CHOSEN, color="#888888", ls="--", lw=1.0, zorder=1)
        for pool, colour, mark, label in POOLS:
            if pool is None:
                base, curve = extra_hits(np.arange(M), edge)
                size = M
            else:
                runs = [extra_hits(rng.choice(M, pool, replace=False), edge) for _ in range(REPS)]
                base = float(np.mean([r[0] for r in runs]))
                curve = np.mean([r[1] for r in runs], axis=0)
                size = pool
            ax.plot(KAPPAS, curve, "-", color=colour, lw=1.6, marker=mark, ms=3.4, label=label,
                    zorder=3)
            print(f">= {edge} pool {size:,} ({N_DOCK / size:.0%} docked): greedy {base:,.0f} hits; "
                  f"best kappa {KAPPAS[int(np.argmax(curve))]:g} at {curve.max():+,.0f}; "
                  f"kappa 2 {curve[KAPPAS == KAPPA_CHOSEN][0]:+,.0f}; kappa 10 {curve[-1]:+,.0f}")
        ax.set_xlim(0, 10)
        ax.set_ylim(-150, 200)
        old.lab(ax, r"UCB weight $\kappa$", "Extra hits vs greedy (molecules)",
                f"true pProp $\\geq$ {edge:g}")
        ax.legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "hits_vs_kappa.png", dpi=400)
plt.close(fig)
print(f"\ndocking budget fixed at {N_DOCK:,}; wrote hits_vs_kappa.png")
