#!/usr/bin/env python3
"""Does one K mean the same reward for all three deterministic MiniMol models?

K fixes R(p99) / R(median) on the prior set, so the models agree there by construction. This
compares what K does not fix: the reward above p99, which is what the policy climbs towards, and
how far the models agree on which molecules are up there. CPU only, no S3-GFN training.

    python scripts/compare_det_reward_curves.py [--k 500]

Similar R(p99.9) and R(max) mean a K chosen on one model is a fair starting point for the others;
the confirming arms decide. Writes reward_curves_K<k>.png and .csv beside the scored prior sets.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
QS = [5, 50, 90, 99, 99.9, 99.99, 100]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--k", type=float, default=500)
    p.add_argument("--prior-root", type=Path,
                   default=REPO / "outputs/ampc/k_ladder_minimol_det/prior")
    a = p.parse_args()
    models = list(json.loads((REPO / "config/ampc/minimol_det_models.json").read_text()))
    scores = {m: pd.read_csv(a.prior_root / m / "eval/gp_molformer_set.csv").set_index("SMILES")
              for m in models if (a.prior_root / m / "eval/gp_molformer_set.csv").exists()}
    if len(scores) < 2:
        raise SystemExit(f"Need two scored models under {a.prior_root}; found {list(scores)}.")

    rows, (fig, ax) = [], plt.subplots(figsize=(6.5, 4.4))
    tail = np.logspace(0, -4, 200)  # share of the prior set above this score
    for m, d in scores.items():
        r = d["score_pprop_mean_log"].to_numpy()
        r = r[np.isfinite(r)]
        median = np.percentile(r, 50)
        beta = math.log(a.k) / (np.percentile(r, 99) - median)
        rows.append({"model": m, "beta": beta} | {
            f"R(p{q:g})/R(median)": math.exp(beta * (np.percentile(r, q) - median)) for q in QS})
        ax.plot(tail, np.exp(beta * (np.percentile(r, 100 * (1 - tail)) - median)), lw=1.8, label=m)
    ax.axvline(0.01, color="k", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.grid(alpha=0.3); ax.legend()
    ax.set_xlabel("share of the prior set scoring higher (dotted: p99, equal by construction)")
    ax.set_ylabel("reward relative to the median molecule")
    ax.set_title(f"Reward curves at K = {a.k:g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.prior_root / f"reward_curves_K{a.k:g}.png", dpi=150)
    table = pd.DataFrame(rows)
    table.to_csv(a.prior_root / f"reward_curves_K{a.k:g}.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nagreement on the prior set")
    for x, y in itertools.combinations(scores, 2):
        u, v = scores[x]["pprop_mean"], scores[y]["pprop_mean"].reindex(scores[x].index)
        n = max(1, len(u) // 100)
        shared = len(set(u.nlargest(n).index) & set(v.nlargest(n).index)) / n
        print(f"  {x} vs {y}: Spearman {u.corr(v, method='spearman'):.3f}, top-1% overlap {shared:.2f}")


if __name__ == "__main__":
    main()
