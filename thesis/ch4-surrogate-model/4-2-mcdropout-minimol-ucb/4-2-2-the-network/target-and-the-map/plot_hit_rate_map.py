"""Figure 2.1: the hit-rate map `g`, its peak at pProp 6.32, and its invertible branch.

`y = g(pProp)` is what turns a surrogate prediction into the quantity the reward is defined on.
It is constant below pProp 0 (pProp is -log10 of a library fraction, so 0 is the whole library),
rises steeply, and *turns over* at 6.32 -- a deliberate choice from the collaborating lab, since
higher docking ranks tend to be artifacts. The turnover is why `g` cannot be inverted in general
and why sections 6 and 7 exist.

Usage: python plot_hit_rate_map.py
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
from chapter_common import hit_rate_table, rising_branch, save  # noqa: E402

grid, table = hit_rate_table()
rg, _ = rising_branch(grid, table)
peak = int(np.argmax(table))
p_peak, y_peak = grid[peak], table[peak]
band = table >= 0.9 * y_peak

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

for ax, (lo, hi, logy) in zip(axes, [(-2.0, 12.0, True), (3.0, 9.0, False)]):
    m = (grid >= lo) & (grid <= hi)
    ax.plot(grid[m], table[m], color="#4C72B0", lw=1.8)
    ax.axvline(p_peak, color="#C44E52", ls="--", lw=1.0)
    ax.axvspan(grid[band].min(), grid[band].max(), color="#C44E52", alpha=0.08, lw=0)
    ax.set_xlabel("pProp")
    ax.set_ylabel("y  (hit rate at pKi >= 6.5)")
    ax.grid(alpha=0.3)

axes[0].set_yscale("log")
axes[0].axvspan(rg[0], rg[-1], color="#55A868", alpha=0.10, lw=0)
axes[0].set_title("the whole map (log y): constant below 0, invertible on [0, 6.32]")
axes[0].annotate(f"floor {table[0]:.3e}", xy=(-1.6, table[0]), fontsize=8,
                 xytext=(-1.6, table[0] * 1e4), arrowprops=dict(arrowstyle="->", lw=0.8))
axes[1].set_title("where the molecules are (linear y)")
axes[1].annotate(f"peak  pProp {p_peak:.3f},  y {y_peak:.4f}", xy=(p_peak, y_peak),
                 xytext=(p_peak - 2.6, y_peak * 0.80), fontsize=9,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
axes[1].annotate(f"within 10% of the peak:\npProp {grid[band].min():.2f} to {grid[band].max():.2f}",
                 xy=(grid[band].min(), 0.9 * y_peak), xytext=(3.2, y_peak * 0.45), fontsize=8)

fig.suptitle("The hit-rate map g: the reward concentrates the policy near pProp 6.32, "
             "it does not maximise pProp", y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "hit_rate_map.png")
print(f"peak pProp {p_peak:.3f}, y {y_peak:.4f}; invertible branch "
      f"[{rg[0]:.2f}, {rg[-1]:.2f}]; floor {table[0]:.4e}; "
      f">=90% of peak over pProp [{grid[band].min():.2f}, {grid[band].max():.2f}]")
