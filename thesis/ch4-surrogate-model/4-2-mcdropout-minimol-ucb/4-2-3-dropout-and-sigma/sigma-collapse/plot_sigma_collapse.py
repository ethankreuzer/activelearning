"""Figure 9.1 — why table 9.3 needs a matched control.

sigma_after / sigma_before against the round-r predicted mean, for the molecules whose labels
arrived that round and for those never picked. One panel per refit.

The figure exists to make one thing visible: the never-picked curve is BELOW 1 in the bulk and
rises ABOVE 1 at the predicted mean where the picks actually live, so a control averaged over all
unpicked molecules reports "no change" in the second refit while a control matched on the
predicted mean reports a real collapse. That is the correction the subsection turns on, and
without this panel a reader has to take it from the prose.

kappa 0, the greedy arm, where the gap between the two controls is widest. Both seeds are drawn
faintly behind their mean, as in 5_2_three_round_replay.

    python plot_sigma_collapse.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

REPLAY = Path("/home/mila/k/kreuzere/finetune_minimol/outputs/kappa_replay")
OUT = Path(__file__).resolve().parent
KAPPA = 0
SEEDS = (0, 1)
BIN_W = 0.25
MIN_IN_BIN = 50
#: Treatment keeps the chapter's blue; the control is a recessive grey rather than the chapter's
#: orange, because orange means kappa = 2 everywhere else here and the entity is different.
#: Pair checked for CVD separation: normal-vision OKLab dE 16.9, worst of
#: deuteranopia/protanopia/tritanopia 15.0 (floors 15 and 8). Both lines are direct-labelled, so
#: identity never rests on colour alone.
C_PICKED, C_REST = "#4C72B0", "#999999"
C_RULE = "#C9C9C9"


def curves(arm: Path, r: int):
    """Per-bin sigma ratio for the round-r picks and for the never-picked rows."""
    before = np.load(arm / f"round{r}/screen_samples.npy")
    after = np.load(arm / f"round{r + 1}/screen_samples.npy")
    sd_b, sd_a, mean_b = before.std(0, ddof=1), after.std(0, ddof=1), before.mean(0)

    picked = np.zeros(before.shape[1], bool)
    picked[pd.read_csv(arm / f"round{r}/picks.csv").row.values] = True
    seen = np.zeros_like(picked)
    for rr in range(1, r + 1):
        seen[pd.read_csv(arm / f"round{rr}/picks.csv").row.values] = True

    edges = np.arange(np.floor(mean_b.min() * 4) / 4, mean_b.max() + BIN_W, BIN_W)
    which = np.digitize(mean_b, edges) - 1
    out = {"centres": edges[:-1] + BIN_W / 2}
    for name, group in (("picked", picked), ("rest", ~seen)):
        ratio = np.full(len(edges) - 1, np.nan)
        for b in range(len(edges) - 1):
            sel = (which == b) & group
            if sel.sum() >= MIN_IN_BIN:
                ratio[b] = sd_a[sel].mean() / sd_b[sel].mean()
        out[name] = ratio
    out["pick_lo"], out["pick_hi"] = np.percentile(mean_b[picked], [5, 95])
    return out


fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
for ax, r, title in zip(axes, (1, 2),
                        ("first refit (round 1 → 2)", "second refit (round 2 → 3)")):
    per_seed = [curves(REPLAY / f"kappa{KAPPA}" / f"seed{s}", r) for s in SEEDS]
    centres = per_seed[0]["centres"]
    lo = float(np.mean([c["pick_lo"] for c in per_seed]))
    hi = float(np.mean([c["pick_hi"] for c in per_seed]))

    ax.axhline(1.0, color=C_RULE, lw=1.2, ls="--", zorder=1)
    ax.axvspan(lo, hi, color=C_PICKED, alpha=0.07, lw=0, zorder=0)
    ax.text((lo + hi) / 2, 1.295, "where the picks live", color=C_PICKED, fontsize=8,
            ha="center", va="top")

    for name, colour, label in (("rest", C_REST, "never picked"),
                                ("picked", C_PICKED, "labels arrived")):
        for c in per_seed:
            ax.plot(centres, c[name], color=colour, lw=0.8, alpha=0.35, zorder=2)
        mean = np.nanmean([c[name] for c in per_seed], axis=0)
        ax.plot(centres, mean, color=colour, lw=2.0, zorder=3, label=label)
        keep = np.flatnonzero(~np.isnan(mean))
        if len(keep):
            j = keep[-1]
            ax.annotate(label, (centres[j], mean[j]), xytext=(4, 0),
                        textcoords="offset points", color=colour, fontsize=8,
                        ha="left", va="center")

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("predicted pProp before the refit")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(centres[0], 7.1)
    ax.set_ylim(0.45, 1.3)

axes[0].set_ylabel("σ after the refit / σ before")
axes[0].legend(loc="lower left", fontsize=8, frameon=False)
fig.suptitle("The spread falls where labels arrive — but only a control matched on the "
             "prediction shows it (κ = 0)", y=0.99, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sigma_collapse.{ext}", dpi=200, bbox_inches="tight")

# The numbers the panels are read for, printed so the figure can be checked against table 9.3.
for r in (1, 2):
    for s in SEEDS:
        c = curves(REPLAY / f"kappa{KAPPA}" / f"seed{s}", r)
        band = (c["centres"] >= c["pick_lo"]) & (c["centres"] <= c["pick_hi"])
        print(f"r{r}->r{r+1} seed {s}: inside the pick band, picked "
              f"{np.nanmean(c['picked'][band]):.3f}  never-picked {np.nanmean(c['rest'][band]):.3f}"
              f"   | over every bin, never-picked {np.nanmean(c['rest']):.3f}")
print(f"wrote {OUT / 'sigma_collapse.png'}")
