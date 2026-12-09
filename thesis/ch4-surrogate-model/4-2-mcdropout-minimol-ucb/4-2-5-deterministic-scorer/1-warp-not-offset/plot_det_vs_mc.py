"""Figure 10.1: one deterministic pass is a monotone warp of the T = 100 mean, not an offset.

With kappa = 0 only the mean reaches the reward, so the question is whether 100 stochastic passes
beat one dropout-off forward. They agree on the ordering at Spearman 0.998 -- but the deterministic
pass reads about 0.4 pProp higher at the top and slightly lower at the bottom, and the size of the
shift tracks the MC spread. That warp is why rankings transfer across the change and threshold
counts and beta do not.

Usage: python plot_det_vs_mc.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    if (_p / "chapter_common.py").exists() or (_p / "make_chapter_figures.py").exists():
        sys.path.insert(0, str(_p))
from chapter_common import FT, GRID, save  # noqa: E402

DET = FT / "reports/deterministic_vs_mc"
SEED = "seed0"
BANDS = [(-9, 1), (1, 2), (2, 3), (3, 4), (4, 4.5), (4.5, 5), (5, 5.5), (5.5, 20)]

passes = np.load(GRID / SEED / "samples_screen.npy", mmap_mode="r")
passes = np.asarray(passes, dtype=np.float64)
mc, sd = passes.mean(axis=0), passes.std(axis=0)
det = np.load(DET / f"det_e7b59f31_{SEED}.npy").astype(np.float64)
rho = spearmanr(det, mc).statistic

fig, (ax, band_ax) = plt.subplots(1, 2, figsize=(11.2, 4.6))

lo, hi = min(mc.min(), det.min()), max(mc.max(), det.max())
ax.hexbin(mc, det, gridsize=85, mincnt=1, cmap="viridis", bins="log")
ax.plot([lo, hi], [lo, hi], color="#C44E52", lw=1.3, ls="--", label="y = x")
ax.set_xlabel("MC mean of 100 passes (pProp)")
ax.set_ylabel("one deterministic pass, dropout off (pProp)")
ax.set_title(f"Agreement: Spearman {rho:.4f}", fontsize=10)
ax.legend(loc="upper left", fontsize=8)
for cut, colour in ((5.0, "#DD8452"),):
    ax.axvline(cut, color=colour, lw=1.0, alpha=0.7)
    ax.axhline(cut, color=colour, lw=1.0, alpha=0.7)
both = int(((mc >= 5) & (det >= 5)).sum())
only_det = int(((mc < 5) & (det >= 5)).sum())
only_mc = int(((mc >= 5) & (det < 5)).sum())
ax.text(0.98, 0.04, f"at the pProp 5 cut:\nboth {both:,}\nonly det {only_det:,}\nonly mc100 "
                    f"{only_mc:,}  (nested)", transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9))

centres, shifts, spreads, counts = [], [], [], []
for blo, bhi in BANDS:
    m = (mc >= blo) & (mc < bhi)
    if not m.any():
        continue
    centres.append(mc[m].mean())
    shifts.append((det[m] - mc[m]).mean())
    spreads.append(sd[m].mean())
    counts.append(int(m.sum()))
    print(f"band [{blo}, {bhi}): n {counts[-1]:>7,}  shift {shifts[-1]:+.3f}  "
          f"mean SD {spreads[-1]:.3f}")

band_ax.plot(centres, shifts, "-o", color="#4C72B0", lw=1.8, ms=5, label="mean (det - mc100)")
band_ax.axhline(0, color="0.3", lw=1.0)
band_ax.set_xlabel("band of the MC mean (pProp)")
band_ax.set_ylabel("mean det - mc100 (pProp)")
band_ax.grid(alpha=0.3)
twin = band_ax.twinx()
twin.plot(centres, spreads, "--s", color="#55A868", lw=1.4, ms=4, label="mean MC SD")
twin.set_ylabel("mean MC SD over 100 passes")
handles = band_ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
labels = band_ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
band_ax.legend(handles, labels, loc="upper left", fontsize=8)
band_ax.set_title("The shift grows with the band, and tracks the MC spread", fontsize=10)

fig.suptitle(f"One deterministic pass against the T = 100 mean, {SEED}, "
             f"{len(mc):,} screen molecules", y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "det_vs_mc100.png")
print(f"Spearman {rho:.4f}; overall bias {np.mean(det - mc):+.4f}; "
      f">=5 counts: mc100 {int((mc >= 5).sum()):,}, det {int((det >= 5).sum()):,}")
