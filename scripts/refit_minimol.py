"""Refit the MiniMol surrogate by hand, outside the active-learning loop.

    python scripts/refit_minimol.py prepare docked.csv --out ROUND_DIR [--earlier ROUND_DIR ...]
    python scripts/refit_minimol.py refit config/ampc/minimol_refit/smart47.yaml --out MODEL_DIR \
        [--docked ROUND_DIR ...]

``docked.csv`` needs the columns ``smiles`` and ``pprop``. Both commands return at once when their
output is already finished.
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from activelearning.applications.molecules.minimol_refit import (
    RefitHyperparameters,
    refit,
)
from activelearning.applications.molecules.minimol_refit_data import prepare_round


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "refit"))
    parser.add_argument("input", type=Path, help="docked CSV, or hyperparameter YAML")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, nargs="*", default=[])
    parser.add_argument("--docked", type=Path, nargs="*", default=[])
    parser.add_argument("--data-dir", type=Path, default=Path("data/minimol_refit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/minimol_refit"))
    parser.add_argument("--package-path", type=Path, default=Path("minimol_ampc_encoder"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.command == "prepare":
        frame = pd.read_csv(args.input)
        meta = prepare_round(
            frame["smiles"], frame["pprop"], args.out,
            data_dir=args.data_dir, package_path=args.package_path,
            earlier=args.earlier, seed=args.seed,
        )
    else:
        meta = refit(
            RefitHyperparameters(**yaml.safe_load(args.input.read_text())), args.out,
            data_dir=args.data_dir, cache_dir=args.cache_dir, package_path=args.package_path,
            docked=args.docked, seed=args.seed,
        )
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
