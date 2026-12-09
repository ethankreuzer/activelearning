"""Figure 5.1: three rounds with a refit each round, and the exploration gap never closes.

The only experiment in the chapter where the surrogate actually learns from what was picked:
kappa 0/5/10/20/50, two seeds, 10,000 picks per round from the 230,887-molecule labelled screen,
the model refit from scratch each round on the 300k set plus every pick so far. If exploring paid
back, the kappa > 0 curves would steepen in rounds 2-3.

Usage: python plot_replay_hits.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    if (_p / "chapter_common.py").exists() or (_p / "make_chapter_figures.py").exists():
        sys.path.insert(0, str(_p))
from chapter_common import FT, save  # noqa: E402

REPLAY = FT / "outputs/kappa_replay"
COLOURS = {0: "#4C72B0", 5: "#55A868", 10: "#DD8452", 20: "#C44E52", 50: "#8172B3"}

runs = defaultdict(lambda: defaultdict(dict))   # kappa -> seed -> round -> cumulative hits
random_per_round = None
for path in sorted(REPLAY.glob("kappa*/seed*/round*/metrics.json")):
    m = json.loads(path.read_text())
    runs[int(m["kappa"])][m["seed"]][m["round"]] = m["cumulative_hits"]
    random_per_round = m["random_expected_hits"]
    pool_hits = m["pool_hits_total"]

fig, (ax, bar) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                              gridspec_kw={"width_ratios": [1.6, 1.0]})
rounds = [1, 2, 3]
final = {}
for kappa in sorted(runs):
    seeds = sorted(runs[kappa])
    curves = np.array([[runs[kappa][s][r] for r in rounds] for s in seeds], dtype=float)
    mean = curves.mean(axis=0)
    final[kappa] = mean[-1]
    for curve in curves:
        ax.plot(rounds, curve, color=COLOURS[kappa], alpha=0.30, lw=0.9)
    ax.plot(rounds, mean, color=COLOURS[kappa], lw=1.9, marker="o", ms=4,
            label=f"kappa = {kappa}  ({len(seeds)} seeds)")
    print(f"kappa {kappa:>2}: " + "  ".join(f"r{r} {v:,.0f}" for r, v in zip(rounds, mean)))

ax.plot(rounds, [random_per_round * r for r in rounds], color="0.45", ls=":", lw=1.4,
        label=f"random picking ({random_per_round:,.0f} per round)")
ax.axhline(pool_hits, color="0.2", ls="--", lw=1.0)
ax.annotate(f"every hit in the pool ({pool_hits:,})", xy=(1.05, pool_hits), fontsize=8,
            va="bottom")
ax.set_xticks(rounds)
ax.set_xlabel("round (10,000 picks each, surrogate refit between rounds)")
ax.set_ylabel("cumulative hits found (true pProp >= 5)")
ax.set_title("Cumulative hits against round", fontsize=10)
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.3)

base = final[0]
ks = sorted(final)
bar.barh([str(k) for k in ks], [100 * (final[k] - base) / base for k in ks],
         color=[COLOURS[k] for k in ks])
bar.axvline(0, color="0.3", lw=1.0)
bar.set_xlabel("round-3 cumulative hits vs kappa = 0 (%)")
bar.set_ylabel("kappa")
bar.set_title(f"No kappa above 0 caught up\n(kappa 0 = {base:,.0f} hits)", fontsize=10)
bar.grid(alpha=0.3, axis="x")
for i, k in enumerate(ks):
    pct = 100 * (final[k] - base) / base
    label = f"{final[k]:,.0f} ({pct:+.1f}%)  " if pct else f"{final[k]:,.0f}  "
    bar.text(min(pct, 0), i, label, va="center", ha="right", fontsize=8)
bar.set_xlim(min(100 * (final[k] - base) / base for k in ks) * 1.55, 3)

fig.suptitle("The kappa replay: exploring cost hits in round 1 and never earned them back",
             y=0.99, fontsize=11)
save(fig, Path(__file__).resolve().parent / "replay_cumulative_hits.png")
