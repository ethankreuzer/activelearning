#!/usr/bin/env python3
"""Score the prior set with one deterministic MiniMol surrogate, so beta and the floor exist.

    python scripts/minimol_det_prior.py smart47

1. PARITY. Scores 2,000 screen molecules and compares them with the pProp that
   ``finetune_minimol`` saved when it trained the checkpoint. Not expected to be exact: those
   used cached graphs, and the Laplacian eigenvectors in a graph depend on the machine that
   built it (2026-12-12: median difference 0.002 pProp, max 0.10 over 200 molecules, and 3e-6 on
   identical graphs). Stops if the difference is larger than that explains.
2. NOISE. One constant noise SD on ``y``, the RMSE on the labelled screen, for ``gp_total_std``
   only. It enters no score, reward, beta or generation.
3. PRIOR. The 83,811 GP-MoLFormer molecules, the policy's step-0 distribution, to
   ``eval/gp_molformer_set.csv`` in the layout of the other ladders. ``std_latent`` is 0.

``k_ladder_params.py --column score_pprop_mean_log`` turns the last column into beta and the floor.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import TypeAdapter

from activelearning.runtime import RuntimeContext
from activelearning.acquisition.mc_pprop_ucb import PPropMean
from activelearning.surrogate.config import SurrogateConfig
from activelearning.utils.types import Candidate

REPO = Path(__file__).resolve().parent.parent
FT = REPO.parent / "finetune_minimol"
MODELS = json.loads((REPO / "config/ampc/minimol_det_models.json").read_text())
PRIOR = REPO / "cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt"
SCREEN = FT / "data/surrogate_v1/ampc_val_screen_232k_labelled.csv"
MAX_MEDIAN, MAX_P99 = 0.01, 0.15


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model", choices=sorted(MODELS))
    p.add_argument("--out-root", type=Path, default=REPO / "outputs/ampc/k_ladder_minimol_det/prior")
    p.add_argument("--run-dir", type=Path, help="trained run to score (default: the model's)")
    p.add_argument("--limit", type=int, help="first N prior molecules; tests only")
    p.add_argument("--parity-n", type=int, default=2000)
    a = p.parse_args()
    out = a.out_root / a.model
    if (out / "eval/gp_molformer_set.csv").exists():
        raise SystemExit(f"{out} already holds prior scores; not overwriting.")
    run = a.run_dir or (FT / "outputs/surrogate_pprop_v1/al_models"
                        / MODELS[a.model]["config_id"] / "seed0")

    surrogate = TypeAdapter(SurrogateConfig).validate_python(dict(
        type="DeterministicMiniMolSurrogate", state_path=str(run / "final.pt"),
        package_path=str(REPO / "minimol_ampc_encoder"),
        hitrate_params=str(REPO / "ampc_hitrate_fits/fitted_params.json"),
        score_pprop_table=str(REPO / "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df"))).build()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    surrogate.bind_runtime_context(RuntimeContext(device=device, dtype=torch.float32))
    surrogate.fit([])

    saved = pd.read_csv(run / "predictions_screen.csv", usecols=["smiles", "mean"])
    sample = saved.sample(min(a.parity_n, len(saved)), random_state=0)
    diff = surrogate.sample_training_pprop(sample["smiles"].tolist())[0] - sample["mean"].to_numpy()
    gap = np.abs(diff)
    parity = {"n": len(sample), "median": float(np.median(gap)),
              "p99": float(np.quantile(gap, 0.99)), "max": float(gap.max()),
              "bias": float(diff.mean())}
    print("parity with finetune_minimol, pProp:", json.dumps(parity), flush=True)
    if not (parity["median"] <= MAX_MEDIAN and parity["p99"] <= MAX_P99):
        raise SystemExit("The restored surrogate does not reproduce its training-time predictions.")

    labels = pd.read_csv(SCREEN, usecols=["SMILES", "y"]).drop_duplicates("SMILES")
    merged = saved.merge(labels, left_on="smiles", right_on="SMILES", how="inner")
    if len(merged) != len(saved):
        raise SystemExit(f"{len(saved) - len(merged)} screen predictions have no label.")
    error = surrogate.to_y_double(merged["mean"].to_numpy()) - merged["y"].to_numpy()
    noise = float(np.sqrt(np.mean(error**2)))

    smiles = [s.strip() for s in PRIOR.read_text().splitlines() if s.strip()][: a.limit]
    pprop, std = surrogate.predict_pprop_moments(smiles)
    mean = surrogate.pool_samples(smiles)[0].astype(np.float64)
    acquisition = PPropMean()
    acquisition.update(surrogate)
    # From the kept pool predictions, so value and log belong to the pprop_mean beside them.
    value = np.array(acquisition.score([Candidate(x=s) for s in smiles]))
    with np.errstate(divide="ignore"):
        log = np.log(value)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "noise_fit.json").write_text(json.dumps(
        {"noise_std": noise, "rule": "RMSE on y over the labelled screen", "n": len(merged)},
        indent=1) + "\n")
    (out / "meta.json").write_text(json.dumps(
        {"model": a.model, **MODELS[a.model], "checkpoint": str(run / "final.pt"),
         "checkpoint_sha256": surrogate.checkpoint_sha256, "prior": str(PRIOR),
         "prior_sha256": hashlib.sha256(PRIOR.read_bytes()).hexdigest(), "n": len(smiles),
         "parity": parity, "unfeaturized": sorted(surrogate.unfeaturized), "device": str(device)},
        indent=1) + "\n")
    pd.DataFrame({"SMILES": smiles, "pprop_mean": pprop, "pprop_std": std, "mean": mean,
                  "std_latent": np.zeros(len(smiles)), "std_total": np.full(len(smiles), noise),
                  "score_pprop_mean_value": value, "score_pprop_mean_log": log}
                 ).to_csv(out / "eval/gp_molformer_set.csv", index=False)
    print(f"{a.model}: n={len(smiles)}  noise {noise:.4f}  log score p5 {np.percentile(log, 5):.3f}  "
          f"median {np.median(log):.3f}  p99 {np.percentile(log, 99):.3f}  -> {out}")


if __name__ == "__main__":
    main()
