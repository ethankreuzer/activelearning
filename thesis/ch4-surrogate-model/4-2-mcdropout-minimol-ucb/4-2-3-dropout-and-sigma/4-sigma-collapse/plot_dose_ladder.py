"""Figure 4.2.3.1: how the MC spread responds to new labels --- amount, and place.

Reads finetune_minimol/outputs/label_dose/, written by src/label_dose_ladder.py:
24 refits = 4 doses (500/1,500/5,000/15,000) x 2 placements x 3 surrogate seeds.

The two placements are what make the figure an experiment rather than an observation. Both label
a fixed 30,000-molecule pool, but `tail` draws its pool from the top of the predicted range
(mean predicted pProp 4.29) and `uniform` draws it at random from the screen (2.08, the screen's
own mean). If sigma is model uncertainty it should fall around whichever pool was labelled, so
the two arms should fall in different PLACES. If instead both fall in the same place, sigma is
tracking the prediction rather than where the data arrived.

(a) Dose-response: median fall in sigma inside the labelled pool, against the number of labels,
    one line per placement, with the no-new-labels control.
(b) Locality: median fall against predicted pProp at the largest dose, one line per placement.
    The tail arm should fall at the top, the uniform arm across the range.

The control is the other seeds' base models: the same data and recipe under a different training
seed, so it carries the retraining noise any real fall has to beat.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_dose_ladder.py
"""
import json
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
import make_chapter_figures as old  # noqa: E402

plt = old.plt
RUNS = Path("/home/mila/k/kreuzere/finetune_minimol/outputs/label_dose")
GRID = Path("/home/mila/k/kreuzere/finetune_minimol/outputs/surrogate_pprop_v1/stage2_v1/e7b59f31")
BASES = {0: GRID / "seed0", 1: GRID / "seed1", 2: RUNS / "base_seed2/model"}
DOSES = (500, 1_500, 5_000, 15_000)
PLACEMENTS = ("tail", "uniform")
SEEDS = (0, 1, 2)
COL = {"tail": "#0072B2", "uniform": "#009E73"}
C_CTL, RULE = "#E69F00", "#666666"
N_BINS = 20
POOL_SEED = 0


def cell(placement, dose, seed):
    return RUNS / f"{placement}_d{dose}_seed{seed}_pool{POOL_SEED}"


def have(placement, dose, seed):
    return (cell(placement, dose, seed) / "result.json").exists()


# ---- panel (a): dose response, straight from the per-run summaries -------------------------
pool_fall = np.full((len(PLACEMENTS), len(DOSES), len(SEEDS)), np.nan)
ctl_fall = np.full_like(pool_fall, np.nan)
effect = np.full((len(PLACEMENTS), len(DOSES), len(SEEDS), 2), np.nan)
for p, placement in enumerate(PLACEMENTS):
    for d, dose in enumerate(DOSES):
        for s, seed in enumerate(SEEDS):
            if not have(placement, dose, seed):
                continue
            r = json.loads((cell(placement, dose, seed) / "result.json").read_text())
            pool_fall[p, d, s] = r["pool_median_fall_pct"]
            ctl_fall[p, d, s] = r["pool_control_median_fall_pct"]
            effect[p, d, s] = r["effect_pct"], r["effect_se"]

# ---- panel (b): where the fall lands, at the largest dose ----------------------------------
sd_before = {s: np.load(BASES[s] / "samples_screen.npy").std(0, ddof=1) for s in SEEDS
             if (BASES[s] / "samples_screen.npy").exists()}
mu = {s: np.load(BASES[s] / "samples_screen.npy").mean(0) for s in sd_before}
curves = {}
for placement in PLACEMENTS:
    per_seed = []
    for seed in sd_before:
        if not have(placement, DOSES[-1], seed):
            continue
        after = np.load(cell(placement, DOSES[-1], seed) / "model/samples_screen.npy").std(0, ddof=1)
        b = np.digitize(mu[seed], np.quantile(mu[seed], np.linspace(0, 1, N_BINS + 1)[1:-1]))
        per_seed.append([[np.median(mu[seed][b == k]),
                          100 * np.median(1 - after[b == k] / sd_before[seed][b == k])]
                         for k in range(N_BINS)])
    if per_seed:
        curves[placement] = np.array(per_seed).mean(0)

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")

    for p, placement in enumerate(PLACEMENTS):
        a.plot(DOSES, np.nanmean(pool_fall[p], axis=1), "-", color=COL[placement], lw=1.6,
               marker="o", ms=4, zorder=3, label=f"{placement} pool")
        for s in range(len(SEEDS)):
            a.plot(DOSES, pool_fall[p, :, s], ls="", marker="o", ms=3.2,
                   mfc=COL[placement], mec="white", mew=0.5, zorder=4)
    a.plot(DOSES, np.nanmean(ctl_fall.reshape(-1, len(SEEDS)), axis=1)[:len(DOSES)], "-",
           color=C_CTL, lw=1.4, marker="o", ms=3, zorder=2, label="no new labels")
    a.axhline(0, color=RULE, lw=0.8, zorder=1)
    a.set_xscale("log")
    a.set_xticks(DOSES, [f"{d:,}" for d in DOSES])
    old.lab(a, "Labels added", "Median fall in SD (%)", "(a) More labels, more fall")
    a.legend(frameon=False, loc="upper left")

    for placement, c in curves.items():
        b.plot(c[:, 0], c[:, 1], "-", color=COL[placement], lw=1.6, marker="o", ms=3, zorder=3,
               label=f"{placement} pool")
    b.axhline(0, color=RULE, lw=0.8, zorder=1)
    old.lab(b, "Predicted pProp (bin median)", "Median fall in SD (%)",
            f"(b) Where it falls, at {DOSES[-1]:,}")
    b.legend(frameon=False, loc="upper left")

    fig.savefig(HERE / "dose_ladder.png", dpi=400)
plt.close(fig)
print("wrote dose_ladder.png")

print(f"{'cell':26s} {'pool fall':>10s} {'control':>9s} {'labelled-withheld':>19s}")
for p, placement in enumerate(PLACEMENTS):
    for d, dose in enumerate(DOSES):
        n = np.sum(~np.isnan(pool_fall[p, d]))
        if not n:
            print(f"{placement} d{dose:<6,} {'MISSING':>35s}")
            continue
        e = np.nanmean(effect[p, d, :, 0])
        print(f"{placement:8s} d{dose:<6,} ({n} seeds) {np.nanmean(pool_fall[p, d]):9.2f}% "
              f"{np.nanmean(ctl_fall[p, d]):8.2f}% {e:+18.2f}%")
