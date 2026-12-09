"""Figure 4.2.2: choosing the trunk and head dropout rates over the 4 x 4 grid.

Two criteria over the 32 models (16 cells x 2 seeds): how well the MC SD ranks errors among
molecules with similar predictions, and RMSE. Both seeds of every cell are drawn, because the
gap between the chosen cell and the best one is smaller than the gap between two seeds of the
same cell -- which is the figure's point and is invisible in a plot of seed means.

Data: finetune_minimol/outputs/surrogate_pprop_v1/stage2_v1/_analysis/per_model.csv.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_dropout_grid.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists() or (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import FT  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
HEAD_COL = {0.05: "#0072B2", 0.1: "#009E73", 0.2: "#E69F00", 0.5: "#CC79A7"}  # Okabe-Ito
CHOSEN = (0.05, 0.2)
GRID = FT / "outputs/surrogate_pprop_v1/stage2_v1/_analysis/per_model.csv"

m = pd.read_csv(GRID)
if len(m) != 32:
    raise SystemExit(f"expected 32 models, found {len(m)}")
trunks = sorted(m.trunk.unique())
heads = sorted(m["head"].unique())

panels = [("sigma_err_within_mu", "Does SD rank errors?", "Mean within-group Spearman"),
          ("rmse", "Prediction error", "RMSE, pProp")]

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.8), sharex=True, layout="constrained")
    for ax, (col, title, ylabel) in zip(axes, panels):
        for i, head in enumerate(heads):
            colour, off = HEAD_COL[head], (i - 1.5) * 0.08
            g = m[m["head"] == head]
            xs = np.arange(len(trunks)) + off
            ax.plot(xs, [g[g.trunk == t][col].mean() for t in trunks], "-", color=colour,
                    lw=1.4, zorder=3, label=f"{head:g}")
            for x, t in zip(xs, trunks):  # both seeds, as a span with end dots
                v = g[g.trunk == t][col].to_numpy()
                ax.plot([x, x], [v.min(), v.max()], color=colour, lw=0.8, alpha=0.85, zorder=2)
                ax.plot([x, x], [v.min(), v.max()], marker="o", ls="", ms=2.2, color=colour, zorder=4)
        c = m[(m.trunk == CHOSEN[0]) & (m["head"] == CHOSEN[1])][col]
        ax.scatter([trunks.index(CHOSEN[0]) + (heads.index(CHOSEN[1]) - 1.5) * 0.08], [c.mean()],
                   s=90, facecolors="none", edgecolors="#222222", lw=1.1, zorder=5)
        ax.set_xticks(range(len(trunks)), [f"{t:g}" for t in trunks])
        ax.set_xlim(-0.4, len(trunks) - 0.6)
        old.lab(ax, "Trunk dropout" if ax is axes[-1] else "", ylabel, title)
    axes[0].legend(title="Head dropout", frameon=False, ncol=4, loc="lower center",
                   title_fontsize=8.5)
    fig.savefig(HERE / "dropout_grid.png", dpi=400)
plt.close(fig)
print("wrote dropout_grid.png")

for col in ("sigma_err_within_mu", "rmse"):
    g = m.groupby(["trunk", "head"])[col]
    mean, span = g.mean(), g.max() - g.min()
    best = mean.idxmax() if col == "sigma_err_within_mu" else mean.idxmin()
    gap = abs(mean[best] - mean[CHOSEN])
    print(f"{col}: chosen {mean[CHOSEN]:.4f}, best {mean[best]:.4f} at {best}, "
          f"gap {gap:.4f}; seed span median {span.median():.4f}, max {span.max():.4f}")
