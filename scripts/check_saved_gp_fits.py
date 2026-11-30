"""Reload each round's saved GP and compare it with what the run predicted.

Pass the same config files and overrides the run used. Needs a GPU.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch

from activelearning.main import process_arguments
from activelearning.surrogate.subset_gp import load_fit
from activelearning.utils.types import Candidate

_ROWS = 500
_TOLERANCE = 1e-3


def main() -> None:
    """Exit non-zero if any reloaded fit disagrees with its round."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--expect",
        nargs="+",
        required=True,
        choices=("exact", "elbo"),
        help="Model of each round, in order.",
    )
    parser.add_argument("config", nargs="+", help="Config files and overrides.")
    args = parser.parse_args()

    _, cfg, _, _ = process_arguments(args.config)
    passed = True
    for index, kind in enumerate(args.expect):
        surrogate = cfg.surrogate.build()
        surrogate.bind_runtime_context(cfg.runtime.build())
        model = surrogate._initial if kind == "exact" else surrogate._switched
        load_fit(args.run_dir / "training_subsets", index, model)

        scored = (
            args.run_dir
            / "artifacts/acquisition/general"
            / f"round_{index + 1:04d}/scored_samples.csv"
        )
        with scored.open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r["gp_mean"]][:_ROWS]
        predicted = model.predict(
            [Candidate(x=r["x"], fidelity=int(r["fidelity"])) for r in rows]
        )["mean"]
        worst = max(
            abs(a - float(r["gp_mean"])) for a, r in zip(predicted, rows, strict=True)
        )
        ok = math.isfinite(worst) and worst <= _TOLERANCE
        passed &= ok
        print(
            f"{'PASS' if ok else 'FAIL'}: fit {index} ({kind}), {len(rows)} molecules, "
            f"largest gp_mean difference {worst:.2e}"
        )
        del surrogate, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
