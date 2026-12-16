"""Share of molecules above each predicted pProp: VarGrad, RTB, the prior and the ideal policy.

K = 1000, "." blocked, seeds 42 and 43. The ideal is the 83,811-molecule prior sample reweighted by
the reward exp(beta * max(log score, floor)), so its far tail rests on few molecules; it is drawn
only where at least 10 prior molecules lie above the cut.
"""
import csv

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import BLUE, GREEN, GREY, INK, ROOT, STYLE, arm, json, np, plt, pool_pprop, save

params = json.loads((arm(1000, 42, "_nodot") / "arm_params.json").read_text())
with open(ROOT / "prior/smart47/eval/gp_molformer_set.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))
prior = np.array([float(r["pprop_mean"]) for r in rows])
score = np.array([float(r["score_pprop_mean_log"]) for r in rows])
weight = np.exp(params["beta"] * np.maximum(score, params["log_score_floor"]))
weight /= weight.sum()
print("ideal: effective sample size", round(1 / (weight ** 2).sum()))
cuts = np.arange(0, 6.01, 0.05)
shown = np.array([(prior >= c).sum() >= 10 for c in cuts])


def survival(values, w=None):
    w = np.full(len(values), 1 / len(values)) if w is None else w
    return np.array([100 * w[values >= c].sum() for c in cuts])


with plt.rc_context(STYLE):
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    curves = [(survival(prior), GREY, "prior", shown), (survival(prior, weight), INK, "ideal", shown)]
    for suffix, colour, name in (("_nodot", BLUE, "VarGrad"), ("_nodot-rtb", GREEN, "RTB")):
        for i, seed in enumerate((42, 43)):
            values = pool_pprop(arm(1000, seed, suffix))
            mask = np.array([(values >= c).sum() >= 10 for c in cuts])
            curves.append((survival(values), colour, f"{name}, two seeds" if i == 0 else None, mask))
    for y, colour, name, mask in curves:
        ax.plot(cuts[mask], y[mask], "-", color=colour, lw=1.6, label=name)
        print(name, "share >= 4:", round(y[np.argmin(abs(cuts - 4))], 2))
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("predicted pProp cut")
    ax.set_ylabel("share of molecules above the cut (%)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "pprop_survival.png")
