"""Figure 2.1: the hit-rate map g from pProp to binding probability, over the range molecules occupy.

g is constant below pProp 0 (pProp is -log10 of a library fraction, so 0 is the whole library),
rises steeply, and turns over at 6.32: past that, higher docking ranks are treated as artifacts.
The library histogram behind the curve shows that essentially every real molecule sits on the
rising branch, so the turnover is reached only by extrapolation.

Drawn at the printed width in the thesis house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_hit_rate_map.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists() or (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import hit_rate_table  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
C_MAP, C_LIB, RULE = "#0072B2", "#CCCCCC", "#666666"
LIB_HIST = (Path(__file__).resolve().parents[2] / "ch3-datasets/train-sets/library_pprop_hist.npz")

grid, table = hit_rate_table()
peak = int(np.argmax(table))
p_peak, y_peak = grid[peak], table[peak]
band = table >= 0.9 * y_peak

z = np.load(LIB_HIST)
lib_bins, lib_counts, lib_n = z["bins"], z["counts"], int(z["n"])
lib_centers = 0.5 * (lib_bins[:-1] + lib_bins[1:])
lib_share = lib_counts / lib_n

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 9, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    bg = ax.twinx()
    bg.fill_between(lib_centers, lib_share, step="mid", color=C_LIB, lw=0.0, zorder=1)
    bg.set_ylim(0, lib_share.max() * 3.2)
    bg.set_yticks([])
    for side in ("top", "right", "left"):
        bg.spines[side].set_visible(False)

    m = (grid >= 0.0) & (grid <= 9.0)
    ax.plot(grid[m], table[m], color=C_MAP, lw=1.6, zorder=3, label="$y = g(\\mathrm{pProp})$")
    ax.axvline(p_peak, color=RULE, ls="-", lw=0.8, zorder=2)
    ax.plot([p_peak], [y_peak], marker="o", ms=4, color=RULE, zorder=4)
    ax.text(p_peak - 0.12, 0.97, f"peak, pProp {p_peak:.2f}", transform=ax.get_xaxis_transform(),
            rotation=90, ha="right", va="top", fontsize=8, color="#444444", zorder=4)
    ax.fill_between([0, 0], [0], [0], color=C_LIB, label="Library (10M uniform sample)")

    ax.set_xlim(0, 9)
    ax.set_ylim(0, y_peak * 1.12)
    ax.set_zorder(bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    old.lab(ax, "pProp", "Binding probability $y$")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(HERE / "hit_rate_map.png", dpi=400)
plt.close(fig)
print("wrote hit_rate_map.png")
print(f"peak pProp {p_peak:.3f}, y {y_peak:.4f}; floor {table[0]:.4e}; "
      f">=90% of peak over pProp [{grid[band].min():.2f}, {grid[band].max():.2f}]")
share_above = lib_counts[lib_centers >= p_peak].sum() / lib_n
print(f"library share at or above the peak: {share_above:.3e} "
      f"({share_above * 1e7:.1f} per 10M); library max bin centre {lib_centers[lib_counts > 0].max():.2f}")
