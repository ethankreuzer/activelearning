"""Score a fixed molecule set against the restored surrogate, for cross-cluster diffing.

Every Mila reward-shape arm of 2026-10-28 stayed at ``prior_divergence`` ~0 with
``reward/raw_mean`` pinned exactly at its floor, while every Nibi arm learned. The
configs are identical, so the split is environmental. This script isolates where: it
restores the surrogate exactly as a run does, scores the SAME molecules on each
cluster, and writes a small artifact to diff.

What it separates:

- the restored GP itself -- ``fit_hyperparameters`` (lengthscale, outputscale, noise)
  come straight from the loaded state, so a mismatch means the state did not restore;
- the encoder -- ``feature_checksum`` over the encoded matrix. The 300,000 training
  molecules load from ``feature_cache_path``, but anything the policy generates is
  encoded live by MiniMol, so an encoder that differs across clusters moves only the
  uncached rows. Pass ``--smiles-from`` a generated pool to cover that case;
- the acquisition -- ``fallback_active`` and ``botorch_acqf_built``, plus per-molecule
  GIBBON scores. A fallback candidate set or a missing BoTorch acquisition would make
  every score degenerate without failing the run.

Usage, same molecules on both sides::

    # on Mila, covering live-encoded molecules
    python scripts/compare_surrogate_across_clusters.py config/ampc/reward_shape_svgp300k.yaml \\
        --smiles-from outputs/ampc/reward_shape_mila/<arm>/generated_pool_round_0001.csv \\
        --out /scratch/$USER/xcluster/mila.csv

    # copy mila.csv to Nibi, then feed its own SMILES back in
    python scripts/compare_surrogate_across_clusters.py config/ampc/reward_shape_svgp300k.yaml \\
        --smiles-from mila.csv --out /scratch/$USER/xcluster/nibi.csv

Then diff ``*.summary.json`` and join the CSVs on ``smiles``.

Needs a GPU node (the config asks for cuda); never run it on a login node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

#: Candidates per acquisition call, matching the config's score_chunk_size.
SCORE_CHUNK = 256
#: Columns a --smiles-from file may carry the molecules in, in priority order.
SMILES_COLUMNS = ("smiles", "SMILE", "SMILES", "x")


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Split our own flags from the config paths and Hydra-style overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--smiles-from",
        type=Path,
        default=None,
        help="CSV of molecules to score. Without it, a deterministic stride over the "
        "training set is used, which only exercises cached features.",
    )
    parser.add_argument("--n", type=int, default=1000)
    args, config_args = parser.parse_known_args(argv)
    if not any("=" not in arg for arg in config_args):
        raise SystemExit("At least one config file path must be provided.")
    return args, config_args


def read_smiles_column(path: Path, limit: int) -> list[str]:
    """Read the first `limit` molecules from whichever SMILES column `path` has."""
    import pandas as pd

    frame = pd.read_csv(path)
    for column in SMILES_COLUMNS:
        if column in frame.columns:
            values = [str(v) for v in frame[column].tolist() if isinstance(v, str)]
            if not values:
                raise SystemExit(f"Column {column!r} in {path} holds no strings.")
            return values[:limit]
    raise SystemExit(f"{path} has none of the columns {SMILES_COLUMNS}.")


def checksum(array: np.ndarray) -> str:
    """Stable digest of an array's bytes, rounded so last-bit noise does not alarm."""
    rounded = np.round(np.asarray(array, dtype=np.float64), 6)
    return hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest()[:16]


def gp_hyperparameters(surrogate: Any) -> dict[str, Any]:
    """Pull the restored kernel and noise values out of the built model."""
    model = getattr(surrogate, "_model", None)
    if model is None:
        return {}
    out: dict[str, Any] = {}

    def scalar(obj: Any, path: str) -> None:
        node: Any = obj
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                return
        try:
            out[path] = float(np.asarray(node.detach().cpu()).ravel()[0])
        except Exception:  # noqa: BLE001 - a missing shape is just an absent value
            return

    scalar(model, "covar_module.base_kernel.lengthscale")
    scalar(model, "covar_module.outputscale")
    scalar(model, "likelihood.noise")
    scalar(model, "mean_module.constant")
    inducing = getattr(
        getattr(model, "variational_strategy", None), "inducing_points", None
    )
    if inducing is not None:
        values = inducing.detach().cpu().numpy()
        out["inducing_shape"] = list(values.shape)
        out["inducing_checksum"] = checksum(values)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Restore the surrogate, score the fixed molecule set and write the artifact."""
    args, config_args = parse_args(argv)

    from activelearning.main import process_arguments
    from activelearning.runtime import bind_runtime_context
    from activelearning.utils.seeding import set_global_seed
    from activelearning.utils.types import Candidate, filter_finite_target_observations

    raw_cfg, cfg, config_paths, _ = process_arguments(config_args)

    # Encoding anything before the training data would publish that small set as the
    # feature cache, as surrogate_eval_fit.py warns. Refuse rather than corrupt it.
    encoder_cfg = dict(dict(getattr(cfg, "_content", {}) or {}).get("surrogate", {}))
    cache_path = getattr(
        getattr(getattr(cfg, "surrogate", None), "encoder", None),
        "feature_cache_path",
        None,
    )
    if cache_path is not None and not Path(cache_path).exists():
        raise SystemExit(
            f"The encoder feature cache {cache_path} does not exist; build it first."
        )
    del encoder_cfg

    set_global_seed(cfg.runtime.seed)
    dataset = cfg.dataset.build()
    surrogate = cfg.surrogate.build()
    acquisition = cfg.acquisition.build()
    runtime_context = cfg.runtime.build(logger=None)
    bind_runtime_context([dataset, surrogate, acquisition], runtime_context)

    observations = list(
        filter_finite_target_observations(dataset.get_observations_iterable())
    )
    print(f"Loaded {len(observations)} finite observations.", flush=True)

    # fit() is what triggers the state restore; it must run before the eval molecules
    # are encoded so the training rows reach the cache first.
    set_global_seed(cfg.runtime.seed)
    surrogate.fit(observations)
    hyper = gp_hyperparameters(surrogate)
    print("restored hyperparameters:", json.dumps(hyper, indent=2), flush=True)

    set_global_seed(cfg.runtime.seed)
    acquisition.update(surrogate, observations)
    fallback_active = bool(getattr(acquisition, "_fallback_active", False))
    acqf_built = getattr(acquisition, "_botorch_acqf", None) is not None
    print(f"fallback_active={fallback_active} botorch_acqf_built={acqf_built}", flush=True)

    if args.smiles_from is not None:
        smiles = read_smiles_column(args.smiles_from, args.n)
        source = str(args.smiles_from)
    else:
        stride = max(1, len(observations) // args.n)
        smiles = [str(observations[i].x) for i in range(0, len(observations), stride)]
        smiles = smiles[: args.n]
        source = f"training stride {stride}"
    print(f"Scoring {len(smiles)} molecules from {source}.", flush=True)

    train_smiles = {str(observation.x) for observation in observations}
    candidates = [Candidate(x=value, fidelity=None) for value in smiles]

    set_global_seed(cfg.runtime.seed)
    features = surrogate.encode_candidates(candidates).detach().cpu().numpy()
    prediction = surrogate.predict(candidates)
    mean = np.asarray(prediction["mean"], dtype=np.float64).ravel()
    std = np.asarray(prediction["std"], dtype=np.float64).ravel()

    scores: list[float] = []
    for start in range(0, len(candidates), SCORE_CHUNK):
        scores.extend(acquisition.score(candidates[start : start + SCORE_CHUNK]))
    acq = np.asarray(scores, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_acq = np.where(acq > 0, np.log(acq), -np.inf)

    import pandas as pd

    in_train = np.array([s in train_smiles for s in smiles])
    frame = pd.DataFrame(
        {
            "smiles": smiles,
            "in_train": in_train,
            "feature_norm": np.linalg.norm(features, axis=1),
            "gp_mean": mean,
            "gp_std": std,
            "acq": acq,
            "log_acq": log_acq,
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    import torch

    finite_log = log_acq[np.isfinite(log_acq)]
    summary = {
        "host": platform.node(),
        "config_paths": [str(p) for p in config_paths],
        "smiles_source": source,
        "n_molecules": len(smiles),
        "n_in_train": int(in_train.sum()),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
        "python": sys.version.split()[0],
        "fit_hyperparameters": hyper,
        "fallback_active": fallback_active,
        "botorch_acqf_built": acqf_built,
        "feature_checksum": checksum(features),
        "feature_shape": list(features.shape),
        "gp_mean_checksum": checksum(mean),
        "acq_zero_fraction": float((acq <= 0).mean()),
        "stats": {
            "gp_mean": [float(mean.min()), float(mean.mean()), float(mean.max())],
            "gp_std": [float(std.min()), float(std.mean()), float(std.max())],
            "acq_max": float(acq.max()),
            "log_acq_median": float(np.median(finite_log)) if finite_log.size else None,
            "log_acq_p99": float(np.percentile(finite_log, 99))
            if finite_log.size
            else None,
        },
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"\nWrote {args.out} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
