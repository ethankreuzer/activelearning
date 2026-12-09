"""Figure 4.2.4.1 (redesign): the sigma-mean coupling, and what it does to the ranking.

The cloud version of this figure spent two thirds of its canvas on empty space to say something
about CONDITIONAL spread, so it is measured directly here instead.

(a) For each percentile bin of the mean, the interquartile range of the SD divided by its median:
    "once you know the mean, how much is the SD still free to vary". On y it is small everywhere
    -- SD_y is nearly a function of the mean, which is the delta-method prediction
    SD_y = g'(pProp) * SD_pProp with g' roughly proportional to y. On pProp it is several times
    larger, so sigma there carries information the mean does not.

(b) The consequence, which is NOT the same size as the mechanism. Selecting the top 1000 of the
    prior set by mean + kappa*SD and overlapping with the kappa = 0 (greedy) selection. At
    kappa = 2, the weight the UCB arm uses, the two scales are nearly indistinguishable; the gap
    only opens at large kappa. Reporting (a) without (b) would overclaim, and (b) is a number a
    committee can recompute.

x in (a) is the mean's percentile rather than its value, so both scales share one axis.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title and no
statistics box, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_spread_and_reordering.py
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
COL = {"$y$": "#0072B2", "pProp": "#E69F00"}      # Okabe-Ito, one colour per scale
KAPPA_OP = 2.0                                     # the weight the UCB arm actually uses
TOP_K = 1000
N_BINS = 20

y, pprop = prior_passes()
scales = (("$y$", y.mean(0), y.std(0)), ("pProp", pprop.mean(0), pprop.std(0)))
kappas = np.linspace(0, 10, 51)

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")

    for unit, mean, sd in scales:
        # (a) spread of the SD that survives conditioning on the mean, per percentile bin.
        order = np.argsort(mean)
        bins = np.array_split(order, N_BINS)
        centres = np.array([100.0 * (i + 0.5) / N_BINS for i in range(N_BINS)])
        disp = np.array([(np.percentile(sd[b], 75) - np.percentile(sd[b], 25))
                         / np.median(sd[b]) for b in bins])
        axes[0].plot(centres, disp, "-", color=COL[unit], lw=1.6, marker="o", ms=3.2,
                     label=unit, zorder=3)
        print(f"{unit:6s}: median IQR/median of SD within mean-bin = {np.median(disp):.3f}")

        # (b) how far mean + kappa*SD moves the top-1000 away from greedy.
        greedy = set(np.argpartition(-mean, TOP_K)[:TOP_K].tolist())
        ov = []
        for kap in kappas:
            s = mean + kap * sd
            ov.append(len(greedy & set(np.argpartition(-s, TOP_K)[:TOP_K].tolist())) / TOP_K)
        axes[1].plot(kappas, 100 * np.array(ov), "-", color=COL[unit], lw=1.6, label=unit,
                     zorder=3)
        at_op = np.interp(KAPPA_OP, kappas, ov)
        axes[1].plot([KAPPA_OP], [100 * at_op], marker="o", ms=4.5, color=COL[unit], zorder=4)
        print(f"{unit:6s}: top-{TOP_K} overlap with greedy  kappa=2 {100 * at_op:.1f}%  "
              f"kappa=10 {100 * ov[-1]:.1f}%")

    axes[1].axvline(KAPPA_OP, color="#888888", ls="--", lw=1.0, zorder=1)
    axes[1].text(KAPPA_OP + 0.2, 32, r"$\kappa = 2$, the arm", fontsize=8, color="#555555",
                 rotation=90, va="bottom")
    axes[0].set_xlim(0, 100)
    axes[0].set_ylim(0, None)
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(30, 101)
    old.lab(axes[0], "Percentile of the mean prediction", "IQR / median of SD within bin",
            "(a) Spread of SD left by the mean")
    old.lab(axes[1], r"UCB weight $\kappa$", f"Top-{TOP_K} overlap with greedy (%)",
            "(b) What that does to the ranking")
    for ax in axes:
        ax.legend(frameon=False, loc="best")
    fig.savefig(HERE / "spread_and_reordering.png", dpi=400)
plt.close(fig)
print("wrote spread_and_reordering.png")
