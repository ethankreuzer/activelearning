"""Figure of section 5.2: validity at the end of training against K, for the four surrogates,
all trained with VarGrad and the "." token still allowed.

Validity = valid / generated pooled over the last 100 of the 5,000 training steps. One dot per
sampler seed (every seed with a finished arm on disk), the line joins the seed means.
Only arms with the plain name (no _nodot / _rtb suffix) are used: the corrected sampler is
5.3 onwards. The network is smart47, the one model run across the whole ladder; it is desalted,
the GPs' rejection of salts is described in 5.6.1.
Usage: python plot_validity_vs_K.py [--pll pll-desalt|pll]  (default: the desalted PLL arm, the one used in the thesis)
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import STYLE  # noqa: E402

REPO = Path("/home/mila/k/kreuzere/activelearning")
STEPS, WINDOW = 5000, 100
TRAINING = "training_steps_round_0001.csv"
p = argparse.ArgumentParser()
p.add_argument("--pll", default="pll-desalt", choices=["pll", "pll-desalt"])
args = p.parse_args()

#: label, directory of arms, arm-name stem, colour. Colour is the only thing that tells them apart.
MODELS = [
    ("ExactGP", REPO / "outputs/ampc/k_ladder", "exactgp", "#4C72B0"),
    ("ELBO", REPO / "outputs/ampc/k_ladder", "elbo", "#DD8452"),
    ("PLL", REPO / "outputs/ampc/k_ladder", args.pll, "#55A868"),
    ("Neural network", REPO / "outputs/ampc/k_ladder_minimol_det", "minimol-det-smart47-desalt", "#CC79A7"),
]


def validity(path):
    d = pd.read_csv(path / TRAINING, usecols=["step", "generated", "valid"]).sort_values("step")
    if len(d) != STEPS:
        return None
    d = d.tail(WINDOW)
    return d["valid"].sum() / d["generated"].sum()


def arms(root, stem):
    """{K: {seed: validity}} for the plain-named arms of one surrogate."""
    found = {}
    pattern = re.compile(rf"^kladder_{re.escape(stem)}_K(\d+)_s(\d+)_steps{STEPS}$")
    for d in sorted(root.iterdir()):
        m = pattern.match(d.name)
        if m and (d / TRAINING).exists() and (v := validity(d)) is not None:
            found.setdefault(int(m[1]), {})[int(m[2])] = v
    return found


plt.rcParams.update(STYLE)
fig, ax = plt.subplots(figsize=(6.2, 3.9))
all_k = set()
for label, root, stem, colour in MODELS:
    data = arms(root, stem)
    ks = sorted(data)
    all_k |= set(ks)
    means = [sum(data[k].values()) / len(data[k]) for k in ks]
    for k in ks:
        ax.scatter([k] * len(data[k]), list(data[k].values()), s=16, color=colour, alpha=0.55, zorder=3, lw=0)
    ax.plot(ks, means, color=colour, lw=1.6, label=label, zorder=2)
    ax.scatter(ks, means, s=26, color=colour, zorder=4, lw=0)
    print(label, [(k, round(m, 3), len(data[k])) for k, m in zip(ks, means)])
ax.set_xscale("log")
ax.set_xticks(sorted(all_k)); ax.set_xticklabels(sorted(all_k), rotation=90); ax.minorticks_off()
ax.set_xlabel("$K$"); ax.set_ylabel("Validity at the end of training")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.25, lw=0.5)
ax.legend(loc="lower left", frameon=False)
fig.savefig(Path(__file__).resolve().parent / "validity_vs_K.png", dpi=300, bbox_inches="tight")
print("wrote validity_vs_K.png")
