"""Recompute ``y`` for the 10M uniform-random AmpC subset from the correct pProp.

``data/10M_unif_random_subset.csv`` carries ``y`` values that were derived from a
wrong score -> pProp mapping (``ampc_hitrate_fits/data/full_scores.df``). The
dock scores themselves are right, so the fix is:

1. read ``score`` for every SMILES from ``data/ampc_unif_random_10M.csv.gz``
   (its ``pprop`` column is the old, wrong one and is not used);
2. map ``score`` to the correct pProp with
   ``ampc_hitrate_fits/data/ampc_full_scores_1p7b.df``;
3. map that pProp to ``y`` with the fitted ``HitRateModel``
   (``ampc_hitrate_fits/fitted_params.json``), the same pProp -> y step the
   oracle uses.

The two input files are streamed in lockstep and every row's SMILES is checked
to match, so a reordered or truncated file fails loudly instead of attaching
``y`` to the wrong molecule. Scores sit on a 0.01 grid, so ``y`` is computed once
per distinct score and looked up, rather than 10M model calls.

As a check, the same pipeline is run with the OLD table (``--old-table``) and
compared with the ``y`` already in the subset file. If that does not reproduce
the existing ``y``, the pipeline differs from the one that built the file and
the corrected values should not be trusted.

The original subset file is never modified; the corrected file is a new path.
Run it as a job (``jobs/fix_unif_random_10m_y.sh``), not on the login node.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("data/ampc_unif_random_10M.csv.gz"))
    parser.add_argument("--subset", type=Path, default=Path("data/10M_unif_random_subset.csv"))
    parser.add_argument(
        "--table", type=Path, default=Path("ampc_hitrate_fits/data/ampc_full_scores_1p7b.df")
    )
    parser.add_argument(
        "--old-table", type=Path, default=Path("ampc_hitrate_fits/data/full_scores.df")
    )
    parser.add_argument("--params", type=Path, default=Path("ampc_hitrate_fits/fitted_params.json"))
    parser.add_argument("--target", default="ampc")
    parser.add_argument("--pki-threshold", type=float, default=6.5)
    parser.add_argument(
        "--output", type=Path, default=Path("data/10M_unif_random_subset_fixed_y.csv")
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Write the subset with ``y`` recomputed from the correct pProp."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # pprop(score) warns per out-of-range score; counted and summarized instead.
    logging.getLogger("activelearning.applications.molecules.hit_rate").setLevel(
        logging.ERROR
    )
    from activelearning.applications.molecules.hit_rate import HitRateModel

    params = json.loads(args.params.read_text())[args.target]
    new_model = HitRateModel(params, args.table)
    old_model = HitRateModel(params, args.old_table)
    threshold = args.pki_threshold

    # score key (score * 100, rounded) -> (new pprop, new y, old-pipeline y)
    cache: dict[int, tuple[float, float, float]] = {}

    def lookup(score: float) -> tuple[float, float, float]:
        key = round(score * 100)
        hit = cache.get(key)
        if hit is None:
            new_pprop = new_model.pprop(score)
            hit = (
                new_pprop,
                new_model.hit_rate_from_pprop(new_pprop, threshold),
                old_model.hit_rate(score, threshold),
            )
            cache[key] = hit
        return hit

    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    n = 0
    n_out_of_range = 0
    max_old_diff = 0.0
    sum_old_y = sum_new_y = 0.0
    n_changed_gt_1e3 = 0

    with (
        gzip.open(args.scores, "rt", newline="") as scores_file,
        open(args.subset, newline="") as subset_file,
        open(tmp, "w", newline="") as out_file,
    ):
        scores_reader = csv.reader(scores_file)
        subset_reader = csv.reader(subset_file)
        writer = csv.writer(out_file, lineterminator="\n")

        scores_header = next(scores_reader)
        subset_header = next(subset_reader)
        if scores_header[:2] != ["SMILES", "score"]:
            raise SystemExit(f"Unexpected header in {args.scores}: {scores_header}")
        if subset_header != ["SMILE", "y", "fidelity"]:
            raise SystemExit(f"Unexpected header in {args.subset}: {subset_header}")
        writer.writerow(subset_header)

        for (smiles, score_text, *_), (smile, y_text, fidelity) in zip(
            scores_reader, subset_reader, strict=True
        ):
            if smiles != smile:
                raise SystemExit(f"SMILES mismatch at data row {n + 1}: {smiles!r} vs {smile!r}")
            score = float(score_text)
            _, new_y, old_pipeline_y = lookup(score)
            if score < new_model.score_min or score > new_model.score_max:
                n_out_of_range += 1
            old_y = float(y_text)
            max_old_diff = max(max_old_diff, abs(old_y - old_pipeline_y))
            sum_old_y += old_y
            sum_new_y += new_y
            n_changed_gt_1e3 += abs(new_y - old_y) > 1e-3
            writer.writerow([smile, repr(new_y), fidelity])
            n += 1

    os.replace(tmp, args.output)

    summary = {
        "rows": n,
        "distinct_scores": len(cache),
        "scores_outside_new_table_range": n_out_of_range,
        "old_pipeline_vs_existing_y_max_abs_diff": max_old_diff,
        "mean_y_old": sum_old_y / n,
        "mean_y_new": sum_new_y / n,
        "rows_with_abs_y_change_gt_1e-3": int(n_changed_gt_1e3),
        "pki_threshold": threshold,
        "table": str(args.table),
        "params": str(args.params),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    LOGGER.info("%s", json.dumps(summary, indent=2))
    if max_old_diff > 1e-6:
        LOGGER.warning(
            "Old table + current model does NOT reproduce the existing y "
            "(max abs diff %.3g); the original y was built differently.",
            max_old_diff,
        )


if __name__ == "__main__":
    sys.exit(main())
