"""Figure 4.2.4.1: on the y scale the SD is the prediction; on pProp it is not.

The work first formed the UCB on y: every dropout pass was mapped through g and the moments
taken afterwards. By the delta method that makes SD_y = g'(pProp) * SD_pProp, and with g'
roughly proportional to y over the data region, SD_y comes out proportional to y. `mean +
kappa*SD` is then close to a monotone rescaling of the mean, which the per-kappa beta
recalibration absorbs exactly -- so kappa could not have changed the ranking, and the 16 y-scale
arms differed only in K. Taking both moments on pProp, before the map, breaks that
proportionality and is what makes kappa a live knob.

The two panels are the same 100 passes over the same 83,811 prior molecules, differing only in
where the map is applied. Axes are linear over each scale's natural range -- y to 0.75, just
past g's peak of 0.666, and pProp to 7, its maximum -- rather than log-log, which makes every
relation look like a line. The cost is that 97% of the prior set sits below y = 0.075, so panel
(a)'s dense mass is crowded at the origin and its visible wedge is the sparse upper tail; the
emptiness of the right-hand side of both panels is itself worth seeing, since it says the prior
set never approaches the top of either scale.

Drawn over the density is the median SD in each of 20 equal-count bins of the mean. On y that
median is a straight line through the origin, which IS the proportionality; on pProp it is not,
and the spread about it is wide. The log-log regression statistics quoted in the caption
(slope 0.80, R2 0.98 on y; 0.36, 0.52 on pProp) are printed by this script but not drawn, since
they are quantities of a log-log fit and would misdescribe these axes.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title and no
statistics box, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_sd_vs_mean.py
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
from chapter_common import prior_passes  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
FIT = "#CC79A7"

y, pprop = prior_passes()
# Titles stay short: at 3.25 in a panel, anything longer is clipped. The caption carries
# "after the map" / "before it". Limits are each scale's natural range, not the data's.
panels = (("(a) Moments on $y$", y.mean(0), y.std(0), "$y$", (0, 0.75), (0, 0.11)),
          ("(b) Moments on pProp", pprop.mean(0), pprop.std(0), "pProp", (0, 7), (0, 0.62)))
N_BINS = 24
MIN_PER_BIN = 50

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")
    for ax, (title, mean, sd, unit, xlim, ylim) in zip(axes, panels):
        keep = (mean > 0) & (sd > 0)
        lm, ls = np.log(mean[keep]), np.log(sd[keep])
        slope, intercept = np.polyfit(lm, ls, 1)
        r2 = 1.0 - np.sum((ls - (slope * lm + intercept)) ** 2) / np.sum((ls - ls.mean()) ** 2)
        corr = float(np.corrcoef(mean[keep], sd[keep])[0, 1])
        ratio = float(np.median(sd[keep] / mean[keep]))

        ax.hexbin(mean, sd, gridsize=60, mincnt=1, cmap="Blues", bins="log", linewidths=0,
                  extent=(xlim[0], xlim[1], ylim[0], ylim[1]), zorder=2)
        # Equal-WIDTH bins over the data's range, not equal-count: the prior set is so
        # concentrated that 20 quantile bins would put every centre below the 97.5th
        # percentile and the line would stop a third of the way across. Bins holding fewer
        # than MIN_PER_BIN molecules are dropped, so the line ends where the data thins
        # rather than running out into noise.
        edges = np.linspace(mean.min(), mean.max(), N_BINS + 1)
        b = np.clip(np.digitize(mean, edges[1:-1]), 0, N_BINS - 1)
        ok = [k for k in range(N_BINS) if (b == k).sum() >= MIN_PER_BIN]
        centres = np.array([np.median(mean[b == k]) for k in ok])
        medians = np.array([np.median(sd[b == k]) for k in ok])
        ax.plot(centres, medians, "-", color=FIT, lw=1.6, marker="o", ms=3, zorder=3,
                label="median SD")
        print(f"   median line spans {centres[0]:.3g} to {centres[-1]:.3g} "
              f"({len(ok)} of {N_BINS} bins, {100 * (b <= max(ok)).mean():.1f}% of molecules)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(False)                      # a density is unreadable through a grid
        old.lab(ax, f"Mean prediction ({unit})", f"SD over 100 passes ({unit})", title)
        ax.legend(frameon=False, loc="upper left")
        print(f"{unit:6s}: corr {corr:.3f}  R2 {r2:.3f}  slope {slope:.3f}  "
              f"median SD/mean {ratio:.3f}")
    fig.savefig(HERE / "sd_vs_mean_both_scales.png", dpi=400)
plt.close(fig)
print("wrote sd_vs_mean_both_scales.png")
