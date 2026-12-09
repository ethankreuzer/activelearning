"""Appendix figure: the y-scale kappa replay, three rounds with a refit between each.

The only experiment in the chapter where the surrogate learns from what was picked: kappa
{0, 5, 10, 20, 50} on the y scale, two seeds each, 10,000 picks per round from the
230,887-molecule labelled screen, the model refit from scratch each round on the 300k training set
plus every pick so far. If exploring paid back, the kappa > 0 curves would steepen in rounds 2-3
and close the gap they open in round 1.

This is the y-scale replay and belongs with the discarded y-scale arms in the appendix; the pProp
replay that settles kappa = 2 is a table in the body (section 4.3 of the outline).

Drawn as one panel. The earlier version carried a second panel of round-3 totals as a bar chart,
which only restated the endpoints of the lines already drawn here, and put the conclusion in a
suptitle; both are gone, and the round-3 totals are printed by this script for the caption.

House style (section 4.1): no in-figure title and no statistics box, those live in the LaTeX
caption, so the font sizes here are true sizes. One hue, since every arm is the same surrogate,
with lightness ordered by kappa; solid lines and filled markers throughout. Per-seed curves are
drawn faintly behind each mean so the seed spread is visible rather than asserted.

The random-picking reference is NOT drawn: at 683 hits a round it sits far below every arm and
forces the axis down, flattening the differences the figure exists to show. The caption carries it
as a number, and the axis starts at 4,000 instead.

Usage: python plot_replay_hits.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in HERE.parents:
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists():
            sys.path.insert(0, str(_c))
        if (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import FT  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
REPLAY = FT / "outputs/kappa_replay"
# One hue (the surrogate), lightness ordered by kappa.
SHADE = {0: "#00405E", 5: "#2E7BAC", 10: "#6BAAD2", 20: "#9CC7E4", 50: "#C9E0F0"}
MARK = {0: "o", 5: "s", 10: "D", 20: "^", 50: "v"}
ROUNDS = [1, 2, 3]

runs = defaultdict(lambda: defaultdict(dict))   # kappa -> seed -> round -> cumulative hits
random_per_round = pool_hits = None
for path in sorted(REPLAY.glob("kappa*/seed*/round*/metrics.json")):
    if "smoke" in str(path):
        continue
    m = json.loads(path.read_text())
    runs[int(m["kappa"])][m["seed"]][m["round"]] = m["cumulative_hits"]
    random_per_round = m["random_expected_hits"]
    pool_hits = m["pool_hits_total"]

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, ax = plt.subplots(figsize=(3.9, 3.3), layout="constrained")
    ax.axhline(pool_hits, color="#888888", ls="--", lw=1.0, zorder=1)
    finals = {}
    for kappa in sorted(runs):
        seeds = sorted(runs[kappa])
        curves = np.array([[runs[kappa][s][r] for r in ROUNDS] for s in seeds], dtype=float)
        mean = curves.mean(axis=0)
        finals[kappa] = mean[-1]
        for curve in curves:                      # seed spread, shown not asserted
            ax.plot(ROUNDS, curve, color=SHADE[kappa], alpha=0.35, lw=0.8, zorder=2)
        ax.plot(ROUNDS, mean, "-", color=SHADE[kappa], lw=1.6, marker=MARK[kappa], ms=3.4,
                label=f"$\\kappa$ = {kappa}", zorder=3)
    ax.set_xticks(ROUNDS)
    ax.set_xlim(0.9, 3.1)
    ax.set_ylim(4_000, 1.05 * pool_hits)   # random picking is far below; see the caption
    old.lab(ax, "Round (10,000 picks each)", r"Cumulative hits, true pProp $\geq$ 5")
    # Below the axes, in one row: the kappa = 50 curve runs through every in-axes corner that
    # is otherwise free, and the top three arms are within 200 hits of each other at round 3,
    # so direct line labels are not an option either.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5,
              handlelength=1.4, columnspacing=1.1, handletextpad=0.5)
    fig.savefig(HERE / "replay_cumulative_hits.png", dpi=400)
plt.close(fig)

base = finals[0]
print(f"pool holds {pool_hits:,} hits; random picking gives {random_per_round:,.0f} per round")
for k in sorted(finals):
    print(f"  kappa {k:>2}: round-3 cumulative {finals[k]:,.0f} "
          f"({100 * (finals[k] - base) / base:+.1f}% vs greedy, "
          f"{100 * finals[k] / pool_hits:.1f}% of the pool's hits)")
print("wrote replay_cumulative_hits.png")
