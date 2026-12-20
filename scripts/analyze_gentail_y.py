"""Show what the generated-tail (``gentail``) molecules' ``y`` is under the corrected mapping.

``cache/ampc/exact_dkl_top_n/gentail.csv`` was built from the oracle observations of
the 10-round run with the OLD score -> pProp table. Those observations keep the
raw dock score (``dock3_raw_score``), so ``y`` can be recomputed:
score -> pProp (``ampc_full_scores_1p7b.df``) -> y (``HitRateModel``).

Analysis only: nothing under ``cache/`` or ``data/`` is written. Outputs go to
``analyze_gentail_y/``.

Validation first: the old table run through the same pipeline must reproduce the
``y`` stored in the observations. If it does not, the new values are not trusted.

Reported:

* the current gentail molecules: old y vs new y, new pProp, how many still clear
  the tail threshold;
* the full docked set: how many molecules would form the gentail if it were rebuilt
  on the corrected y (new y above the threshold and not in the 10M library).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/ampc/single_fidelity_al/sf-10round-5000dock-5000steps-seed42"),
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--gentail", type=Path, default=Path("cache/ampc/exact_dkl_top_n/gentail.csv"))
    parser.add_argument("--library", type=Path, default=Path("data/10M_unif_random_subset.csv"))
    parser.add_argument("--table", type=Path, default=Path("ampc_hitrate_fits/data/ampc_full_scores_1p7b.df"))
    parser.add_argument("--old-table", type=Path, default=Path("ampc_hitrate_fits/data/full_scores.df"))
    parser.add_argument("--params", type=Path, default=Path("ampc_hitrate_fits/fitted_params.json"))
    parser.add_argument("--target", default="ampc")
    parser.add_argument("--pki-threshold", type=float, default=6.5)
    parser.add_argument("--tail-threshold", type=float, default=0.2617481563014626)
    parser.add_argument("--out-dir", type=Path, default=Path("analyze_gentail_y"))
    return parser.parse_args(argv)


def _quantiles(values: pd.Series) -> dict[str, float]:
    return {f"q{q:g}": float(np.quantile(values, q)) for q in QUANTILES}


def main(argv: Sequence[str] | None = None) -> None:
    """Recompute and summarise the gentail ``y`` under the corrected table."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("activelearning.applications.molecules.hit_rate").setLevel(logging.ERROR)
    from activelearning.applications.molecules.hit_rate import HitRateModel

    params = json.loads(args.params.read_text())[args.target]
    new_model = HitRateModel(params, args.table)
    old_model = HitRateModel(params, args.old_table)
    threshold = args.pki_threshold

    frames = []
    for r in range(1, args.rounds + 1):
        path = args.run_dir / "artifacts/oracle/general" / f"round_{r:04d}" / "oracle_query_observations.csv"
        if path.is_file():
            frames.append(pd.read_csv(path, dtype={"x": str}).assign(round=r))
        else:
            LOGGER.warning("missing %s", path)
    obs = pd.concat(frames, ignore_index=True)
    n_raw = len(obs)
    obs = obs.dropna(subset=["y", "dock3_raw_score"]).reset_index(drop=True)
    LOGGER.info("%d observations, %d with y and a dock score", n_raw, len(obs))

    scores = obs["dock3_raw_score"].astype(float)
    cache: dict[int, tuple[float, float, float]] = {}
    for s in scores.unique():
        p_new = new_model.pprop(float(s))
        cache[round(s * 100)] = (
            p_new,
            new_model.hit_rate_from_pprop(p_new, threshold),
            old_model.hit_rate(float(s), threshold),
        )
    keys = scores.map(lambda s: round(s * 100))
    obs["new_pprop"] = keys.map(lambda k: cache[k][0])
    obs["new_y"] = keys.map(lambda k: cache[k][1])
    obs["old_y_recomputed"] = keys.map(lambda k: cache[k][2])

    max_diff = float((obs["old_y_recomputed"] - obs["y"]).abs().max())
    LOGGER.info("old table reproduces stored y: max abs diff %.3g", max_diff)

    # Same dedup as the builder: best OLD y per molecule.
    best = obs.sort_values("y", ascending=False).drop_duplicates("x", keep="first")

    gentail = pd.read_csv(args.gentail, dtype={"SMILES": str})
    merged = gentail.merge(best, left_on="SMILES", right_on="x", how="left", suffixes=("", "_obs"))
    n_unmatched = int(merged["new_y"].isna().sum())
    merged = merged.dropna(subset=["new_y"])
    merged["y_gentail_vs_obs_diff"] = (merged["y"] - merged["y_obs"]).abs()

    lib = set(pd.read_csv(args.library, usecols=["SMILE"], dtype={"SMILE": str})["SMILE"])
    # Rebuild-on-corrected-y candidates: best NEW y per molecule.
    best_new = obs.sort_values("new_y", ascending=False).drop_duplicates("x", keep="first")
    rebuilt = best_new[(best_new["new_y"] > args.tail_threshold) & ~best_new["x"].isin(lib)]

    summary = {
        "observations_with_score": len(obs),
        "unique_docked_molecules": int(obs["x"].nunique()),
        "old_table_reproduces_stored_y_max_abs_diff": max_diff,
        "gentail_rows": len(gentail),
        "gentail_rows_unmatched_to_observations": n_unmatched,
        "gentail_stored_y_vs_observation_y_max_abs_diff": float(merged["y_gentail_vs_obs_diff"].max()),
        "gentail_old_y": _quantiles(merged["y"]),
        "gentail_new_y": _quantiles(merged["new_y"]),
        "gentail_new_pprop": _quantiles(merged["new_pprop"]),
        "gentail_dock_score": _quantiles(merged["dock3_raw_score"].astype(float)),
        "tail_threshold": args.tail_threshold,
        "gentail_rows_new_y_above_threshold": int((merged["new_y"] > args.tail_threshold).sum()),
        "gentail_rows_new_y_ge_0.5": int((merged["new_y"] >= 0.5).sum()),
        "rebuilt_gentail_rows_new_y_above_threshold_not_in_library": len(rebuilt),
        "rebuilt_gentail_new_y": _quantiles(rebuilt["new_y"]) if len(rebuilt) else None,
        "table": str(args.table),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged[["SMILES", "y", "new_y", "new_pprop", "dock3_raw_score"]].rename(
        columns={"y": "old_y"}
    ).to_csv(args.out_dir / "gentail_new_y.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    LOGGER.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
