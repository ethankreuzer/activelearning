#!/usr/bin/env python3
"""Score the prior set with the pProp-scale UCB, so beta and the floor can be derived.

The pProp-scale counterpart of ``scripts/minimol_ucb_prior.py``, and it needs **no GPU**: the
prior set's 100 passes are already saved on the ``y`` scale by that script, and the hit-rate
mapping ``g`` is strictly increasing from pProp 0 to its turning point at 6.32, so every pass
inverts exactly. The inversion is checked by re-deriving the ``y`` moments and comparing them
with the columns the ``y``-scale run wrote.

Writes, under ``--out-root``:

    prior/prior_pprop_samples_T100.npy   the [100, N] inverted pProp passes
    prior/meta.json                      provenance, including the inversion's residuals
    prior/kappa<k>/eval/gp_molformer_set.csv
        SMILES, pprop_mean, pprop_std, mean, std_latent, std_total,
        score_pprop_ucb_value, score_pprop_ucb_log

``k_ladder_params.py --column score_pprop_ucb_log`` reads the last column for K -> beta and the
5th-percentile floor, exactly as it reads ``score_ucb_log`` for the y-scale arms.

    python scripts/minimol_pprop_ucb_prior.py --kappas 0 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from activelearning.applications.molecules.hit_rate import HitRateModel  # noqa: E402
from activelearning.applications.molecules.mc_dropout_minimol import (  # noqa: E402
    pprop_to_y_table,
)

REPO = Path(__file__).resolve().parents[1]
Y_ROOT = REPO / "outputs/ampc/k_ladder_minimol"


def rising_branch(grid: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the strictly increasing part of ``g``, from its low plateau to its peak.

    ``g`` is constant for pProp <= 0 (pProp is ``-log10`` of a library fraction, so 0 is the
    whole library) and turns over at about 6.32, which is why ``y`` cannot be inverted in
    general and the pProp passes are worth saving in their own right.
    """
    peak = int(np.argmax(table))
    grid, table = grid[: peak + 1], table[: peak + 1]
    start = int(np.where(np.diff(table) <= 0)[0].max()) + 1
    grid, table = grid[start:], table[start:]
    if not np.all(np.diff(table) > 0):
        raise ValueError("The rising branch of the pProp-to-y map is not strictly increasing.")
    return grid, table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kappas", type=float, nargs="+", default=[0.0, 2.0])
    parser.add_argument("--y-root", type=Path, default=Y_ROOT,
                        help="Root of the y-scale run, holding prior/.")
    parser.add_argument(
        "--out-root", type=Path, default=REPO / "outputs/ampc/k_ladder_minimol_pprop"
    )
    parser.add_argument("--hitrate-params", type=Path,
                        default=REPO / "ampc_hitrate_fits/fitted_params.json")
    parser.add_argument("--score-pprop-table", type=Path,
                        default=REPO / "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df")
    parser.add_argument("--hitrate-target", default="ampc")
    parser.add_argument("--pki-threshold", type=float, default=6.5)
    parser.add_argument("--tolerance", type=float, default=1e-9,
                        help="Largest tolerated residual when the y moments are re-derived.")
    args = parser.parse_args()

    prior_in = args.y_root / "prior"
    y_passes = np.load(prior_in / "prior_samples_T100.npy").astype(np.float64)
    meta_in = json.loads((prior_in / "meta.json").read_text())
    noise_std = float(json.loads((prior_in / "noise_fit.json").read_text())["noise_std"])
    smiles = Path(meta_in["prior"]).read_text().split()
    if len(smiles) != y_passes.shape[1]:
        raise ValueError(
            f"{len(smiles)} SMILES against {y_passes.shape[1]} columns of passes."
        )

    params = json.loads(args.hitrate_params.read_text())
    params = params.get(args.hitrate_target, params)
    grid, table = pprop_to_y_table(
        HitRateModel(params, args.score_pprop_table), args.pki_threshold
    )
    rg, ry = rising_branch(grid, table)
    print(f"invertible branch: pProp [{rg[0]:.2f}, {rg[-1]:.2f}], y [{ry[0]:.2e}, {ry[-1]:.4f}]")

    above = float(np.mean(y_passes >= ry[-1]))
    below = float(np.mean(y_passes <= ry[0]))
    if above or below:
        raise ValueError(
            f"{above:.3e} of passes are above the map's peak and {below:.3e} below its floor, "
            "so they cannot be inverted; re-score the prior set on the GPU instead."
        )
    pprop = np.interp(y_passes, ry, rg)

    # The check: mapping the inverted passes forward must reproduce the y-scale columns.
    reference = pd.read_csv(prior_in / "kappa0/eval/gp_molformer_set.csv")
    forward = np.interp(pprop, grid, table)
    residual_mean = float(np.abs(forward.mean(axis=0) - reference["mean"].values).max())
    residual_std = float(np.abs(forward.std(axis=0) - reference["std_latent"].values).max())
    print(f"inversion check: max |mean| residual {residual_mean:.3e}, "
          f"max |SD| residual {residual_std:.3e}")
    if max(residual_mean, residual_std) > args.tolerance:
        raise ValueError("The inversion does not reproduce the y-scale moments.")

    mean_p, std_p = pprop.mean(axis=0), pprop.std(axis=0)
    mean_y, std_y = forward.mean(axis=0), forward.std(axis=0)
    total_y = np.sqrt(std_y**2 + noise_std**2)

    out_prior = args.out_root / "prior"
    out_prior.mkdir(parents=True, exist_ok=True)
    np.save(out_prior / "prior_pprop_samples_T100.npy", pprop.astype(np.float32))
    (out_prior / "meta.json").write_text(json.dumps({
        "derived_from": str(prior_in / "prior_samples_T100.npy"),
        "checkpoint": meta_in["checkpoint"],
        "checkpoint_sha256": meta_in["checkpoint_sha256"],
        "prior": meta_in["prior"],
        "prior_sha256": meta_in["prior_sha256"],
        "n": int(pprop.shape[1]),
        "passes": int(pprop.shape[0]),
        "kappas": list(args.kappas),
        "noise_std": noise_std,
        "inversion": {
            "branch_pprop": [float(rg[0]), float(rg[-1])],
            "max_mean_residual": residual_mean,
            "max_std_residual": residual_std,
        },
        "scale": "UCB formed on pProp, mapped through the hit-rate model once",
    }, indent=1))

    for kappa in args.kappas:
        value = np.interp(mean_p + kappa * std_p, grid, table)
        frame = pd.DataFrame({
            "SMILES": smiles,
            "pprop_mean": mean_p,
            "pprop_std": std_p,
            "mean": mean_y,
            "std_latent": std_y,
            "std_total": total_y,
            "score_pprop_ucb_value": value,
            "score_pprop_ucb_log": np.log(value),
        })
        tag = f"kappa{kappa:g}"
        path = args.out_root / "prior" / tag / "eval/gp_molformer_set.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        logs = frame["score_pprop_ucb_log"].to_numpy()
        print(f"{tag}: n={len(frame)}  log score median {np.median(logs):.3f}  "
              f"p99 {np.percentile(logs, 99):.3f}  p5 {np.percentile(logs, 5):.3f}  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
