"""Unfinished molecules and the learned log Z through training, for the RTB arms at K = 1000.

(a) share of training generations that never emit an end token, per 100 steps (6,400 generations).
(b) log Z at each step; the dashed line is the prior set's estimate, log E_prior[R].
"""
import csv
import gzip

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, GREEN, GREY, ORANGE, PINK, STYLE, arm, np, plt, save

ESTIMATE, BIN, STEPS = -6.05, 100, 5000
ARMS = ((42, "_nodot-rtb-nodrop", ORANGE, "no dropout, seed 42"),
        (42, "_nodot-rtb", BLUE, "dropout, seed 42"),
        (43, "_nodot-rtb", GREEN, "dropout, seed 43"),
        (42, "_nodot-rtb-logz-8", PINK, r"dropout, seed 42, $\log Z$ from $-8$"))

with plt.rc_context(STYLE):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 3.0))
    for seed, suffix, colour, name in ARMS:
        path = arm(1000, seed, suffix)
        total, unfinished = np.zeros(STEPS // BIN), np.zeros(STEPS // BIN)
        with gzip.open(path / "trace_train.csv.gz", "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                b = (int(row["step"]) - 1) // BIN
                total[b] += 1
                unfinished[b] += row["finished"] not in ("1", "True")
        assert (total == 64 * BIN).all(), total
        left.plot((np.arange(len(total)) + 0.5) * BIN, 100 * unfinished / total, "-", color=colour,
                  lw=1.6, label=name)
        with open(path / "training_steps_round_0001.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        log_z = [float(r["log_z"]) for r in rows]
        right.plot([int(r["step"]) for r in rows], log_z, "-", color=colour, lw=1.4)
        print(name, "last bin", round(100 * unfinished[-1] / total[-1], 1), "final log_z", log_z[-1])
    right.axhline(ESTIMATE, color=GREY, lw=0.9, ls="--", zorder=0)
    right.text(STEPS, ESTIMATE + 0.05, "prior estimate", ha="right", va="bottom", color=GREY, fontsize=8)
    left.set_ylim(0, 100)
    left.set_ylabel("unfinished generations (%)")
    right.set_ylabel(r"$\log Z$")
    for ax, tag in ((left, "(a)"), (right, "(b)")):
        ax.set_xlabel("training step")
        ax.set_xlim(0, STEPS)
        ax.set_title(tag, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
    handles, labels = left.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.97))
    save(fig, "unfinished_and_log_z.png")
