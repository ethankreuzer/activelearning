"""Plot y (probability of binding) against pProp for the fitted hit-rate model.

y = ``HitRateModel.hit_rate_from_pprop(pprop, pki_threshold)`` with the fitted
parameters in ``ampc_hitrate_fits/fitted_params.json``. This mapping does not
depend on the score/pProp table: the table only decides which pProp a given dock
score gets. Swapping in ``ampc_full_scores_1p7b.df`` therefore moves molecules
along this curve without changing the curve.

Two panels, linear and log y, since y spans several orders of magnitude.
Run through ``jobs/plot_y_vs_pprop.sh``, not on a login node.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--params", type=Path, default=Path("ampc_hitrate_fits/fitted_params.json"))
    parser.add_argument("--table", type=Path, default=Path("ampc_hitrate_fits/data/ampc_full_scores_1p7b.df"))
    parser.add_argument("--target", default="ampc")
    parser.add_argument("--pki-threshold", type=float, default=6.5)
    parser.add_argument("--pprop-max", type=float, default=9.2)
    parser.add_argument("--output", type=Path, default=Path("outputs/y_vs_pprop.png"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate the model on a pProp grid and save the figure."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from activelearning.applications.molecules.hit_rate import HitRateModel

    params = json.loads(args.params.read_text())[args.target]
    model = HitRateModel(params, args.table)
    pprop = np.linspace(0.0, args.pprop_max, 1841)
    y = np.array([model.hit_rate_from_pprop(p, args.pki_threshold) for p in pprop])

    peak = int(np.argmax(y))
    logging.info(
        "y(0)=%.3g  y(5)=%.3g  peak y=%.3g at pProp=%.2f  y(max)=%.3g",
        y[0], model.hit_rate_from_pprop(5.0, args.pki_threshold), y[peak], pprop[peak], y[-1],
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, log in zip(axes, (False, True)):
        ax.plot(pprop, y, color="#1f77b4", lw=2)
        ax.axvline(5.0, color="grey", ls="--", lw=1, label="pProp = 5")
        ax.plot(pprop[peak], y[peak], "o", color="#d62728", label=f"peak at {pprop[peak]:.2f}")
        ax.set_xlabel("pProp")
        ax.set_ylabel("y (P(binding))" + (", log scale" if log else ""))
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"y vs pProp, pKi threshold {args.pki_threshold}, fitted_params.json")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    logging.info("wrote %s", args.output)


if __name__ == "__main__":
    sys.exit(main())
