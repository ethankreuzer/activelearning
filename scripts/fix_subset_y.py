"""Replace ``y`` in subsets of the 10M uniform-random AmpC library with the fixed ``y``.

``data/10M_unif_random_subset.csv`` had ``y`` derived from a wrong score -> pProp
table; ``scripts/fix_unif_random_10m_y.py`` wrote the corrected twin
``data/10M_unif_random_subset_fixed_y.csv`` (same rows, same order). Any file that
was cut from the old library (balanced sets, SVGP scaling sets) carries the old
``y`` and is repaired here by SMILES lookup, with no re-docking.

Two guards make a wrong repair fail loudly instead of silently:

* every SMILES in a target must exist in the library;
* a target's current ``y`` must equal the old library's ``y`` for that SMILES.
  If it does not, the file was not cut from the old library and the lookup
  would attach the wrong values.

The two library files are streamed in lockstep (SMILES checked to match), and
only the needed SMILES are kept in memory. Nothing is written unless every
target passes. Originals are never modified: each target ``X.csv`` produces
``X_fixed_y.csv`` and ``X_fixed_y.json``. Row order, SMILE and fidelity are kept.
Run it as a job (``jobs/fix_subset_y.sh``), not on the login node.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

LOGGER = logging.getLogger(__name__)
HEADER = ["SMILE", "y", "fidelity"]


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("targets", type=Path, nargs="+", help="Subset CSVs to repair.")
    parser.add_argument("--old-library", type=Path, default=Path("data/10M_unif_random_subset.csv"))
    parser.add_argument(
        "--fixed-library", type=Path, default=Path("data/10M_unif_random_subset_fixed_y.csv")
    )
    parser.add_argument("--suffix", default="_fixed_y")
    parser.add_argument("--tol", type=float, default=1e-9)
    return parser.parse_args(argv)


def _read_targets(paths: Sequence[Path]) -> dict[Path, list[list[str]]]:
    tables = {}
    for path in paths:
        with open(path, newline="") as handle:
            reader = csv.reader(handle)
            if next(reader) != HEADER:
                raise SystemExit(f"Unexpected header in {path}")
            tables[path] = list(reader)
    return tables


def _scan_library(
    old_path: Path, fixed_path: Path, wanted: set[str]
) -> tuple[dict[str, tuple[float, str]], int]:
    """Return ``smiles -> (old y, fixed y text)`` for wanted SMILES, and the row count."""
    found: dict[str, tuple[float, str]] = {}
    n = 0
    with open(old_path, newline="") as old_file, open(fixed_path, newline="") as fixed_file:
        old_reader, fixed_reader = csv.reader(old_file), csv.reader(fixed_file)
        if next(old_reader) != HEADER or next(fixed_reader) != HEADER:
            raise SystemExit("Unexpected library header")
        for (smiles, old_y, _), (fixed_smiles, new_y, _) in zip(
            old_reader, fixed_reader, strict=True
        ):
            n += 1
            if smiles != fixed_smiles:
                raise SystemExit(f"Library SMILES mismatch at data row {n}")
            if smiles in wanted:
                prev = found.get(smiles)
                if prev is not None and (prev[1] != new_y or abs(prev[0] - float(old_y)) > 0):
                    raise SystemExit(f"Duplicate SMILES with different y in library: {smiles}")
                found[smiles] = (float(old_y), new_y)
    return found, n


def main(argv: Sequence[str] | None = None) -> None:
    """Repair every target, or write nothing."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tables = _read_targets(args.targets)
    wanted = {row[0] for rows in tables.values() for row in rows}
    found, n_library = _scan_library(args.old_library, args.fixed_library, wanted)
    LOGGER.info("scanned %d library rows; %d/%d wanted SMILES found", n_library, len(found), len(wanted))

    summaries = {}
    problems = []
    for path, rows in tables.items():
        missing = sum(row[0] not in found for row in rows)
        mismatch = sum(
            row[0] in found and abs(float(row[1]) - found[row[0]][0]) > args.tol for row in rows
        )
        if missing or mismatch:
            problems.append(f"{path}: {missing} SMILES not in library, {mismatch} y != old library y")
        summaries[path] = {"missing": missing, "old_y_mismatch": mismatch}
    if problems:
        raise SystemExit("Nothing written.\n" + "\n".join(problems))

    for path, rows in tables.items():
        out = path.with_name(path.stem + args.suffix + path.suffix)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with open(tmp, "w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            for smiles, _, fidelity in rows:
                writer.writerow([smiles, found[smiles][1], fidelity])
        os.replace(tmp, out)
        old = [float(r[1]) for r in rows]
        new = [float(found[r[0]][1]) for r in rows]
        summary = summaries[path] | {
            "rows": len(rows),
            "mean_y_old": sum(old) / len(old),
            "mean_y_new": sum(new) / len(new),
            "rows_y_ge_0.5_old": sum(v >= 0.5 for v in old),
            "rows_y_ge_0.5_new": sum(v >= 0.5 for v in new),
            "max_y_new": max(new),
            "output": str(out),
        }
        out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
        LOGGER.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
