"""Figure 6.3: on the y scale the SD is the prediction; on pProp it is not.

The y-scale UCB mapped every pass through the convex `g` and took moments afterwards, so by the
delta method SD_y = g'(pProp) * SD_pProp, and with g' proportional to y in the data region
SD_y is proportional to y. `mean + kappa * SD` is then a rescaling of the mean, which the per-kappa
beta recalibration absorbs -- the reason 16 arms differed only in K. Forming the UCB on pProp
breaks that proportionality. Same 100 passes over the same 83,811 prior molecules on both panels.

Usage: python plot_sd_vs_mean.py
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
from chapter_common import prior_passes, save  # noqa: E402

y, pprop = prior_passes()
panels = [("y scale: moments taken after mapping through g", y.mean(0), y.std(0), "y"),
          ("pProp scale: moments taken before mapping", pprop.mean(0), pprop.std(0), "pProp")]

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
for ax, (title, mean, sd, unit) in zip(axes, panels):
    keep = (mean > 0) & (sd > 0)
    lm, ls = np.log(mean[keep]), np.log(sd[keep])
    slope, intercept = np.polyfit(lm, ls, 1)
    r2 = 1.0 - np.sum((ls - (slope * lm + intercept)) ** 2) / np.sum((ls - ls.mean()) ** 2)
    corr = float(np.corrcoef(mean, sd)[0, 1])
    ratio = float(np.median(sd / np.where(mean == 0, np.nan, mean)))

    ax.hexbin(mean[keep], sd[keep], xscale="log", yscale="log", gridsize=70, mincnt=1,
              cmap="viridis", bins="log")
    xs = np.linspace(lm.min(), lm.max(), 50)
    ax.plot(np.exp(xs), np.exp(slope * xs + intercept), color="#C44E52", lw=1.6,
            label=f"log SD on log mean: slope {slope:.2f}, $R^2$ = {r2:.3f}")
    ax.set_xlabel(f"mean prediction ({unit})")
    ax.set_ylabel(f"SD over 100 passes ({unit})")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.98, 0.04, f"corr(mean, SD) = {corr:.3f}\nmedian SD/mean = {ratio:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9))
    print(f"{unit}: corr {corr:.3f}  R2 {r2:.3f}  slope {slope:.3f}  median SD/mean {ratio:.3f}")

fig.suptitle("Why kappa could not matter on the y scale: 98% of the log-variance of SD_y "
             "is the prediction itself", y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "sd_vs_mean_both_scales.png")
