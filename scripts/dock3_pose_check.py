"""Check pose saving against real DOCK3 runs. Run on a compute node.

Docks the same molecules twice, once with every pose kept and once with INDOCK's
own -80 mol2 cutoff, then reports pose counts, score agreement and file size.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
import math
from pathlib import Path

import yaml

from activelearning.applications.molecules import dock3_oracle
from activelearning.monitoring.run_writer import JSONLinesRunWriter
from activelearning.oracle.config import Dock3OracleConfig
from activelearning.utils.types import Candidate

_TEMPLATE_CUTOFF = -80.0


def _pick_molecules(path: Path, strong: int, weak: int) -> list[tuple[str, float]]:
    """Pick previously docked molecules on both sides of the -80 cutoff."""
    with path.open(newline="") as handle:
        rows = [
            (row["x"], float(row["dock3_raw_score"]))
            for row in csv.DictReader(handle)
            if not row["dock3_failure_reason"]
        ]
    below = [row for row in rows if row[1] <= _TEMPLATE_CUTOFF][:strong]
    above = [row for row in rows if row[1] > _TEMPLATE_CUTOFF][:weak]
    return below + above


def main() -> None:
    """Run both arms and exit non-zero if a required check fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    block = yaml.safe_load(args.config.read_text())["oracle"]
    oracle = Dock3OracleConfig(**block).build()
    molecules = _pick_molecules(args.observations, strong=10, weak=20)
    candidates = [Candidate(x=smiles, fidelity=1) for smiles, _ in molecules]

    arms = {}
    for name, cutoff in (("all", "1.0e10"), ("template", "-80.00")):
        dock3_oracle._INDOCK_MOL2_CUTOFF_ALL = cutoff
        observations = oracle.query(candidates)
        scores = [o.metadata["dock3_raw_score"] for o in observations]
        arms[name] = (scores, oracle.drain_query_poses())

    all_scores, all_poses = arms["all"]
    template_scores, template_poses = arms["template"]
    posed = {pose.smiles for pose in all_poses}
    template_posed = {pose.smiles for pose in template_poses}

    print("\nsmiles,recorded,all,template,pose_all,pose_template,mol2_blocks")
    blocks = {p.smiles: p.mol2.count("@<TRIPOS>MOLECULE") for p in all_poses}
    for (smiles, recorded), a, b in zip(molecules, all_scores, template_scores):
        print(
            f"{smiles},{recorded},{a},{b},{smiles in posed},"
            f"{smiles in template_posed},{blocks.get(smiles, 0)}"
        )

    writer = JSONLinesRunWriter(args.output_dir)
    writer.record_poses(1, all_poses)
    path = args.output_dir / "artifacts/oracle/general/round_0001/docked_poses.mol2.gz"
    if all_poses:
        size = path.stat().st_size
        print(f"\nPose file: {path}")
        print(f"{size} bytes, {size / len(all_poses):.0f} per pose")
        print(f"Projected for 50,000 poses: {size / len(all_poses) * 5e4 / 1e6:.0f} MB")
        with gzip.open(path, "rt") as handle:
            print("\nFirst 40 lines:")
            print("".join(handle.readlines()[:40]))

    scored = {s for (s, _), a in zip(molecules, all_scores) if math.isfinite(a)}
    checks = {
        "every scored molecule has a pose": bool(scored) and scored <= posed,
        "cutoff does not change scores": all(
            a == b or (math.isnan(a) and math.isnan(b))
            for a, b in zip(all_scores, template_scores)
        ),
    }
    print()
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {label}")
    print(f"Poses kept: {len(all_poses)} all, {len(template_poses)} template cutoff")
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
