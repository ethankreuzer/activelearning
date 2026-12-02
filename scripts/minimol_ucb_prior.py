"""Score the GP-MoLFormer prior set with the MC-dropout MiniMol surrogate, once for all arms.

    python scripts/minimol_ucb_prior.py --out outputs/ampc/k_ladder_minimol/prior

1. Fits the one constant noise value on y (Gaussian NLL, means and SDs held fixed) on the seed 0
   model's saved T = 100 validation-screen passes -> noise_fit.json.
2. Scores the 83,811 prior molecules: T = 100 (as a pool is scored) and, independently, T = 50
   (as the training reward is) -> prior_samples_T100.npy, prior_samples_T50.npy, [T, N] on y.
3. Per kappa, kappa<k>/eval/gp_molformer_set.csv. mean / std_latent / std_total come from T = 100,
   comparable with a pool; score_ucb_value / score_ucb_log, which beta and the floor are derived
   from, come from T = 50 (mean_T50, std_latent_T50), comparable with the training reward.
--limit N is for tests only; k_ladder_params.py refuses fewer than 10,000 rows.
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import TypeAdapter
from scipy.optimize import minimize_scalar

from activelearning.runtime import RuntimeContext
from activelearning.surrogate.config import SurrogateConfig

REPO = Path(__file__).resolve().parent.parent
FT = Path("/home/mila/k/kreuzere/finetune_minimol")
RUN = FT / "outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed0"
SCREEN = FT / "data/surrogate_v1/ampc_val_screen_232k_labelled.csv"
PRIOR = REPO / "cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt"
KAPPAS = (0, 5, 10, 50)


def fit_noise(surrogate):
    """The constant noise SD on y that minimizes the Gaussian NLL of the true screen values."""
    y = pd.read_csv(SCREEN)["y"].to_numpy()
    samples = np.load(RUN / "samples_screen.npy", mmap_mode="r")
    assert samples.shape == (100, len(y)), samples.shape
    mapped = surrogate.to_y(np.asarray(samples)).astype(np.float64)
    mean, var = mapped.mean(0), mapped.var(0)
    err2 = (y - mean) ** 2

    def nll(log_noise):
        total = var + np.exp(2 * log_noise)
        return float(0.5 * np.mean(np.log(2 * np.pi * total) + err2 / total))

    best = minimize_scalar(nll, bounds=(np.log(1e-5), np.log(1.0)), method="bounded",
                           options={"xatol": 1e-8})
    noise = float(np.exp(best.x))
    z = np.abs(y - mean) / np.sqrt(var + noise**2)
    return {"noise_std": noise, "nll": float(best.fun), "n": len(y), "passes": 100,
            "coverage_1sd": float(np.mean(z <= 1)), "coverage_2sd": float(np.mean(z <= 2)),
            "samples": str(RUN / "samples_screen.npy"), "labels": str(SCREEN)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if (a.out / "prior_samples_T100.npy").exists():
        raise SystemExit(f"{a.out} already holds prior samples; not overwriting.")
    a.out.mkdir(parents=True, exist_ok=True)
    surrogate = TypeAdapter(SurrogateConfig).validate_python(dict(
        type="MCDropoutMiniMolSurrogate", state_path=str(RUN / "final.pt"),
        package_path=str(REPO / "minimol_ampc_encoder"),
        hitrate_params=str(REPO / "ampc_hitrate_fits/fitted_params.json"),
        score_pprop_table=str(REPO / "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df"))).build()
    surrogate.bind_runtime_context(RuntimeContext(device=torch.device("cuda"), dtype=torch.float32))
    surrogate.fit([])
    fit = fit_noise(surrogate)
    (a.out / "noise_fit.json").write_text(json.dumps(fit, indent=1) + "\n")
    print(json.dumps(fit, indent=1), flush=True)

    smiles = [s.strip() for s in PRIOR.read_text().splitlines() if s.strip()][: a.limit]
    torch.manual_seed(a.seed)
    t100 = surrogate.pool_samples(smiles)
    np.save(a.out / "prior_samples_T100.npy", t100)
    t50 = surrogate.sample_training(smiles)
    np.save(a.out / "prior_samples_T50.npy", t50)
    mean, std = t100.astype(np.float64).mean(0), t100.astype(np.float64).std(0)
    mean50, std50 = t50.astype(np.float64).mean(0), t50.astype(np.float64).std(0)
    for kappa in KAPPAS:
        value = mean50 + kappa * std50
        with np.errstate(divide="ignore"):
            log = np.log(value)
        path = a.out / f"kappa{kappa}" / "eval"
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"SMILES": smiles, "mean": mean, "std_latent": std,
                      "std_total": np.sqrt(std**2 + fit["noise_std"] ** 2),
                      "mean_T50": mean50, "std_latent_T50": std50,
                      "score_ucb_value": value, "score_ucb_log": log}
                     ).to_csv(path / "gp_molformer_set.csv", index=False)
    (a.out / "meta.json").write_text(json.dumps(
        {"checkpoint": str(surrogate.state_path), "checkpoint_sha256": surrogate.checkpoint_sha256,
         "prior": str(PRIOR), "n": len(smiles), "seed": a.seed, "kappas": KAPPAS,
         "prior_sha256": hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
         "unfeaturized": sorted(surrogate.unfeaturized), "gpu": torch.cuda.get_device_name(0)},
        indent=1) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
