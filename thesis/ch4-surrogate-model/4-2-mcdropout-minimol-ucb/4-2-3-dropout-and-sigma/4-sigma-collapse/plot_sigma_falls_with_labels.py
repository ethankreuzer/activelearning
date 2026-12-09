"""Figure 4.2.3.1: the MC spread falls when labels arrive, and only where they arrive.

The sanity check a dropout sigma has to pass: it should behave like model uncertainty, so
adding labelled molecules should shrink it near them and leave the rest of the screen alone.

Design (outputs/holdout_refit/): the 10,000 highest-acquisition molecules of the screen are
split in half; 5,000 are added to the training set with their labels and the surrogate is refit
from scratch, the other 5,000 are withheld. Four runs: kappa 0 and kappa 20 picks, two surrogate
seeds. The control for "refit, but no new labels" is the other seed of the original pair --- a
refit on the same data --- so it carries the seed-to-seed spread that any real fall must beat.

(a) Median per-molecule fall in sigma, by set. The withheld picks fall as far as the added ones,
    which is the behaviour wanted: the uncertainty drops over a neighbourhood, not at the
    labelled points alone.
(b) The same fall against the predicted mean. It is confined to the top bin, which is where the
    picks are. Elsewhere sigma does not simply hold still: it rises by up to 16% in the lowest
    bins, so a refit redistributes uncertainty rather than only removing it. The control is flat
    across the whole range.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_sigma_falls_with_labels.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
OUT = Path("/home/mila/k/kreuzere/finetune_minimol/outputs")
GRID = OUT / "surrogate_pprop_v1/stage2_v1/e7b59f31"
C_NEW, C_CTL, RULE = "#0072B2", "#E69F00", "#666666"
RUNS = [(k, s) for k in (0, 20) for s in (0, 1)]
SETS = ("added", "withheld", "rest")
SET_LABELS = ("labelled\npicks", "withheld\npicks", "rest of\nthe screen")
N_BINS = 20

passes = {s: np.load(GRID / f"seed{s}/samples_screen.npy") for s in (0, 1)}
sd = {s: passes[s].std(0, ddof=1) for s in (0, 1)}
mu = {s: passes[s].mean(0) for s in (0, 1)}
n_screen = len(sd[0])

fall_by_set = np.zeros((len(RUNS), len(SETS), 2))   # [run, set, (new labels, control)]
curves = np.zeros((len(RUNS), N_BINS, 3))           # [run, bin, (pred, new labels, control)]

for r, (kappa, seed) in enumerate(RUNS):
    d = OUT / f"holdout_refit/kappa{kappa}_seed{seed}_split0"
    after = np.load(d / "model/samples_screen.npy").std(0, ddof=1)
    added = np.load(d / "trained_rows.npy")
    withheld = np.load(d / "withheld_rows.npy")
    rest = np.setdiff1d(np.arange(n_screen), np.concatenate([added, withheld]))
    before, control = sd[seed], sd[1 - seed]

    def median_fall(idx, x):
        return 100 * np.median(1 - x[idx] / before[idx])

    for c, idx in enumerate((added, withheld, rest)):
        fall_by_set[r, c] = median_fall(idx, after), median_fall(idx, control)

    b = np.digitize(mu[seed], np.quantile(mu[seed], np.linspace(0, 1, N_BINS + 1)[1:-1]))
    for k in range(N_BINS):
        i = np.where(b == k)[0]
        curves[r, k] = np.median(mu[seed][i]), median_fall(i, after), median_fall(i, control)

mean_set, mean_curve = fall_by_set.mean(0), curves.mean(0)
x = np.arange(len(SETS))

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")

    for off, j, colour, label in ((-0.2, 0, C_NEW, "Refit with 5,000 new labels"),
                                  (0.2, 1, C_CTL, "Refit, no new labels")):
        a.bar(x + off, mean_set[:, j], 0.4, color=colour, label=label, zorder=2)
        a.plot(np.repeat(x + off, len(RUNS)) + np.tile([-0.07, -0.023, 0.023, 0.07], len(SETS)),
               fall_by_set[:, :, j].T.ravel(), ls="", marker="o", ms=2.8, mfc="none",
               mec="#222222", mew=0.7, zorder=4)
    a.axhline(0, color=RULE, lw=0.8, zorder=1)
    a.set_xticks(x, SET_LABELS)
    a.set_ylim(-12, 48)          # headroom so the legend clears the tallest run marker
    old.lab(a, "", "Median fall in SD (%)", "(a) SD falls when labels arrive")
    a.legend(frameon=False, loc="upper center")

    for r in range(len(RUNS)):
        b.plot(curves[r, :, 0], curves[r, :, 1], "-", color=C_NEW, lw=0.7, alpha=0.35, zorder=2)
        b.plot(curves[r, :, 0], curves[r, :, 2], "-", color=C_CTL, lw=0.7, alpha=0.35, zorder=2)
    b.plot(mean_curve[:, 0], mean_curve[:, 1], "-", color=C_NEW, lw=1.6, marker="o", ms=3, zorder=3)
    b.plot(mean_curve[:, 0], mean_curve[:, 2], "-", color=C_CTL, lw=1.6, marker="o", ms=3, zorder=3)
    b.axhline(0, color=RULE, lw=0.8, zorder=1)
    old.lab(b, "Predicted pProp (bin median)", "Median fall in SD (%)", "(b) Where the fall happens")

    fig.savefig(HERE / "sigma_falls_with_labels.png", dpi=400)
plt.close(fig)
print("wrote sigma_falls_with_labels.png")

for c, name in enumerate(SETS):
    print(f"{name:9s} with labels {mean_set[c,0]:6.1f}%  (runs "
          + ", ".join(f"{v:.1f}" for v in fall_by_set[:, c, 0]) + ")"
          + f"   control {mean_set[c,1]:5.1f}%  (runs "
          + ", ".join(f"{v:.1f}" for v in fall_by_set[:, c, 1]) + ")")
print(f"top bin (pred {mean_curve[-1,0]:.2f}): {mean_curve[-1,1]:.1f}% against control "
      f"{mean_curve[-1,2]:.1f}%; largest fall below it {mean_curve[:-1,1].max():.1f}%")
