"""Figure 7.1: every prior-set pass lies on g's invertible branch, so the inversion is exact.

The pProp-scale UCB needs the prior set scored on pProp, and the prior's 100 y-scale passes were
already on disk. Inverting them costs no GPU -- but only if every pass lies on the strictly
increasing part of `g`, pProp in [0, 6.32]. This figure is that check: the branch, with the
distribution of all 8.4M prior passes on it.

Usage: python plot_invertible_branch.py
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
from chapter_common import hit_rate_table, prior_passes, rising_branch, save  # noqa: E402

grid, table = hit_rate_table()
rg, ry = rising_branch(grid, table)
y, pprop = prior_passes()
above = int((pprop > rg[-1]).sum())
below = int((pprop < rg[0]).sum())

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(rg, ry, color="#4C72B0", lw=1.8, label="g on its rising branch")
ax.set_yscale("log")
ax.set_xlabel("pProp")
ax.set_ylabel("y  (log scale)")
ax.set_xlim(rg[0] - 0.2, rg[-1] + 0.2)
ax.grid(alpha=0.3)

hist = ax.twinx()
hist.hist(pprop.ravel(), bins=240, range=(rg[0], rg[-1]), color="#55A868", alpha=0.35,
          label=f"all {pprop.size:,} prior passes")
hist.set_ylabel("passes per bin")
hist.set_ylim(bottom=0)

p99 = np.percentile(pprop.mean(axis=0), 99)
ax.axvline(p99, color="#C44E52", ls="--", lw=1.0)
ax.annotate(f"prior p99 of the mean: pProp {p99:.2f}\n(below the 3.5 hit threshold)",
            xy=(p99, ry[len(ry) // 2]), xytext=(p99 + 0.35, ry[len(ry) // 3]), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8))

handles = ax.get_legend_handles_labels()[0] + hist.get_legend_handles_labels()[0]
labels = ax.get_legend_handles_labels()[1] + hist.get_legend_handles_labels()[1]
ax.legend(handles, labels, loc="upper left", fontsize=8)
ax.set_title(f"Prior passes against g's invertible branch [{rg[0]:.2f}, {rg[-1]:.2f}]: "
             f"{above} above the peak, {below} below the floor")
save(fig, Path(__file__).resolve().parent / "invertible_branch.png")
print(f"{pprop.size:,} passes; above peak {above}; below floor {below}; "
      f"pass range [{pprop.min():.3f}, {pprop.max():.3f}]; prior p99 of the mean {p99:.3f}")
