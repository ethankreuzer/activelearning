"""Build ``ampc_val_screen_232k_report``: the 59,226-molecule reporting half of the screen.

The reporting half (``screen_split_v1/report_indices.npy``, in finetune_minimol) is the part of the
230,887-molecule screen that shares no scaffold with the 300k train set. Section 5.1 of the thesis is
reported on it, so GIBBON has to be scored on every one of its molecules and not on the 45,850-molecule
acquisition slice (``build_val_screen_acq_set.py``).

Rows are sliced out of the existing ``ampc_val_screen_232k.npy`` feature store, in the source's row
order, so no MiniMol inference is needed and the fingerprints are bit-identical to the predict-only
pass. Every column of the source CSV (SMILES, y, weight) is carried unchanged.

    python -m scripts.build_val_screen_report_set
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts.build_val_screen_acq_set import hash_ordered_strings

SOURCE_SET = "ampc_val_screen_232k"
TARGET_SET = "ampc_val_screen_232k_report"
DEFAULT_SPLIT = Path.home() / "finetune_minimol/data/surrogate_v1/screen_split_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/ampc/exact_dkl_top_n"))
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cache = args.cache_dir
    source_csv, source_npy = cache / f"{SOURCE_SET}.csv", cache / f"{SOURCE_SET}.npy"
    source_manifest = cache / f"{SOURCE_SET}.npy.json"
    for required in (source_csv, source_npy, source_manifest, args.split_dir / "report_indices.npy"):
        if not required.exists():
            print(f"Missing {required}.", file=sys.stderr)
            return 2
    target_csv = cache / f"{TARGET_SET}.csv"
    if target_csv.exists() and not args.overwrite:
        print(f"{target_csv} exists; pass --overwrite to rebuild.", file=sys.stderr)
        return 2

    with source_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0])
    features = np.load(source_npy, mmap_mode="r")
    if features.shape[0] != len(rows):
        print(f"{source_npy} has {features.shape[0]} rows against {len(rows)} in {source_csv}.", file=sys.stderr)
        return 2
    chosen = np.sort(np.load(args.split_dir / "report_indices.npy"))
    if chosen.max() >= len(rows):
        print("report_indices exceed the source set.", file=sys.stderr)
        return 2

    target_npy = cache / f"{TARGET_SET}.npy"
    tmp_npy = target_npy.with_name(target_npy.name + ".tmp")
    with tmp_npy.open("wb") as handle:  # a handle: np.save appends ".npy" to a path that lacks it
        np.save(handle, np.ascontiguousarray(features[chosen]))
    os.replace(tmp_npy, target_npy)

    smiles = [rows[i]["SMILES"] for i in chosen]
    tmp_csv = target_csv.with_name(target_csv.name + ".tmp")
    with tmp_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in chosen:
            writer.writerow(rows[i])
    os.replace(tmp_csv, target_csv)

    manifest = dict(json.loads(source_manifest.read_text()))
    manifest.update({
        "complete": True,
        "shape": [len(chosen), int(features.shape[1])],
        "row_count": len(chosen),
        "input_sha256": hash_ordered_strings(smiles),
        "feature_file": {"name": target_npy.name, "byte_size": target_npy.stat().st_size},
        "sliced_from": SOURCE_SET,
        "selection": {"report_indices": str(args.split_dir / "report_indices.npy"), "rows": int(len(chosen))},
    })
    tmp_manifest = source_manifest.with_name(f"{TARGET_SET}.npy.json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_manifest, cache / f"{TARGET_SET}.npy.json")
    print(f"Wrote {TARGET_SET}: {len(chosen)} rows\n  {target_csv}\n  {target_npy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
