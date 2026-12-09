"""Figure 9.5: kappa changes the generated distribution at no K, while K changes it at every kappa.

Section 8 measures kappa as a *selection* rule on a fixed set. These two arms exist to test what
that cannot see: beta amplifies log-score differences, so a reordering inert under a flat reward
might not be under a steep one. Counting molecules above a predicted-pProp cut, rather than at one
threshold, shows the whole upper tail rather than a single number per arm.

Usage: python plot_survival_curves.py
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
from chapter_common import C_K0, C_K2, KS, pool_pprop_mean, save  # noqa: E402

CUTS = np.linspace(3.0, 5.6, 80)
means = {(kappa, k): pool_pprop_mean(kappa, k) for kappa in (0, 2) for k in KS}

fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.9), sharey=True)
for ax, k in zip(axes, KS):
    for kappa, colour in ((0, C_K0), (2, C_K2)):
        m = means[(kappa, k)]
        counts = [(m >= c).sum() for c in CUTS]
        ax.plot(CUTS, counts, color=colour, lw=1.8, label=f"kappa = {kappa}")
        print(f"K {k:>4} kappa {kappa}: n {len(m):,}  >=4 {int((m >= 4).sum())}  "
              f">=5 {int((m >= 5).sum())}  max {m.max():.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("predicted pProp cut")
    ax.set_title(f"K = {k}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.axvline(4.0, color="0.6", ls=":", lw=1.0)
axes[0].set_ylabel("molecules above the cut (of 100,000)")
axes[0].legend(loc="upper right", fontsize=8)

fig.suptitle("Survival curves of the generated pool: the two kappa curves coincide at every K, "
             "while K moves the whole tail", y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "survival_curves_by_K.png")

# Second figure: all eight arms on one axis, so the K effect and the kappa null sit together.
fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
for kappa, colour, style in ((0, C_K0, "-"), (2, C_K2, "--")):
    for k, width in zip(KS, [0.9, 1.3, 1.8, 2.4]):
        m = means[(kappa, k)]
        ax2.plot(CUTS, [(m >= c).sum() for c in CUTS], style, color=colour, lw=width,
                 label=f"kappa {kappa}, K {k}")
ax2.set_yscale("log")
ax2.set_xlabel("predicted pProp cut")
ax2.set_ylabel("molecules above the cut (of 100,000)")
ax2.set_title("Every arm: line weight is K, colour is kappa", fontsize=10)
ax2.legend(fontsize=7, ncol=2, loc="upper right")
ax2.grid(alpha=0.3)
save(fig2, Path(__file__).resolve().parent / "survival_curves_all_arms.png")
