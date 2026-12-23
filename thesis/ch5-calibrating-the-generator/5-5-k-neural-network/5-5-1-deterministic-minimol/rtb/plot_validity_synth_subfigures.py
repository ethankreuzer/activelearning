"""Validity and synthesizability at the end of training (t = 5k) vs K, side by side.

Same quantities and windows as plot_validity_at_5k_vs_K.py and plot_synthesizability_at_5k_vs_K.py:
validity = valid / generated and synthesizable share = synthesizable / valid, both pooled over the
last 100 training steps (4,901-5,000 of 5,000). One marker per seed, the line is the seed mean.
Seeds per K are ragged (arms.py), so count the markers before reading the mean line.
Usage: python plot_validity_synth_subfigures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from arms import KS, TRAINING, arm, seed_caption, series, OUT, SURR, CLS_COL, CLS_NAME, STEPS

W = min(100, STEPS // 2)


def validity(s, k, sd):
    d = pd.read_csv(arm(s, k, sd) / TRAINING,
                    usecols=["step", "generated", "valid"]).sort_values("step")
    assert len(d) == STEPS, f"{s} K={k} s{sd}: {len(d)} training steps, expected {STEPS}"
    d = d.tail(W)
    return d["valid"].sum() / d["generated"].sum()


def synthesizability(s, k, sd):
    d = pd.read_csv(arm(s, k, sd) / TRAINING,
                    usecols=["step", "valid", "synthesizable"]).sort_values("step")
    assert len(d) == STEPS, f"{s} K={k} s{sd}: {len(d)} training steps, expected {STEPS}"
    d = d.tail(W)
    return d["synthesizable"].sum() / d["valid"].sum()


PANELS = [
    (validity, "Validity", "Fraction valid"),
    (synthesizability, "Synthesizability", "Fraction synthesizable"),
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, (value, title, ylabel) in zip(axes, PANELS):
    for s in SURR:
        xs, ys, ks, means = series(s, TRAINING, value)
        ax.scatter(xs, ys, s=22, color=CLS_COL[s], alpha=0.6, zorder=3)
        ax.plot(ks, means, color=CLS_COL[s], lw=1.8, label=CLS_NAME[s])
        print(title, s, [(k, round(m, 3)) for k, m in zip(ks, means)])
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS, rotation=90, fontsize=8)
    ax.minorticks_off(); ax.set_xlabel("K"); ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "validity_synth_subfigures.png", dpi=150)
