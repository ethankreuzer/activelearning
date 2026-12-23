"""Ablate log GIBBON for the three figure-run GPs on the validation slice.

Single-fidelity GIBBON as BoTorch 0.18.1 evaluates it (qLowerBoundMaxValueEntropy,
q = 1, num_mv_samples = 10, log_space = true, log_output = false). For a candidate x,
with mu and sigma_L its latent mean and std, and sigma_T its std with observation noise:

    gamma_j = (y*_j - mu) / sigma_L
    rho2    = sigma_L**2 / sigma_T**2
    r_j     = phi(gamma_j) / Phi(gamma_j)
    IG_j    = -0.5 * log(1 - rho2 * r_j * (gamma_j + r_j))
    score   = log( mean_j IG_j )

The runs do not save the max-value samples y*_j. They are recovered here by least
squares against the stored score_gibbon_log, and the fit is checked by its residuals
before any ablation is trusted.

Ablations, all on the 45,850-row slice of ampc_val_screen_232k:
  full        : the score as stored, recomputed.
  mean frozen : mu replaced by its Validation-set mean (full 230,887-row set).
  sigma frozen: sigma_L replaced by its Validation-set median; sigma_T follows from the
                arm's constant noise variance.
  rho2 frozen : rho2 replaced by its Validation-set median; gamma left alone. (Extra.)

Run from the activelearning directory:  .venv/bin/python analyze_gibbon_drivers/ablate_gibbon.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "results"
RUNS = {
    "ExactGP": "exact_gp_sweep/n20000_on_pinned",
    "ELBO": "variational_gp_sweep/n20000_elbo_on_s10000",
    "PLL": "variational_gp_sweep/n20000_pll_on_s10000",
}
N_MV = 10
TOP_K = 100
N_RESTARTS = 8
N_FIT_ROWS = 4000  # rows used to recover y*; the reconstruction check uses all rows
SEED = 0


def log_gibbon(mu, sig_l, rho2, ystar):
    """log(mean_j IG_j) per row, computed in log space where the terms underflow."""
    gamma = (ystar[None, :] - mu[:, None]) / sig_l[:, None]
    log_r = norm.logpdf(gamma) - log_ndtr(gamma)
    r = np.exp(log_r)
    rho2 = np.clip(rho2, 1e-300, 1.0)[:, None]
    u = np.minimum(rho2 * r * (gamma + r), 1.0 - 1e-12)
    log_u = np.log(rho2) + log_r + np.log(np.maximum(gamma + r, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        small = np.log(0.5) + log_u + np.log1p(u / 2.0)
        large = np.log(-0.5 * np.log1p(-u))
    log_ig = np.where(u < 1e-6, small, large)
    return logsumexp(log_ig, axis=1) - np.log(ystar.size)


def fit_ystar(mu, sig_l, rho2, target, rng):
    """Recover the N_MV max-value samples from the stored log scores."""
    best_rms, best_y = np.inf, None
    for _ in range(N_RESTARTS):
        x0 = np.sort(rng.uniform(0.02, 0.7, N_MV))
        fit = least_squares(
            lambda ys: log_gibbon(mu, sig_l, rho2, ys) - target,
            x0,
            bounds=(0.0, 1.0),
            x_scale=0.1,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=200,
        )
        rms = float(np.sqrt(np.mean(fit.fun**2)))
        if rms < best_rms:
            best_rms, best_y = rms, np.sort(fit.x)
    return best_y, best_rms


def top_overlap(score_a, score_b, k=TOP_K):
    top_a = set(np.argsort(-score_a)[:k])
    top_b = set(np.argsort(-score_b)[:k])
    return len(top_a & top_b) / k


def main():
    rng = np.random.default_rng(SEED)
    results = {}
    for name, run in RUNS.items():
        eval_dir = ROOT / "outputs/ampc" / run / "eval"
        acq = pd.read_csv(eval_dir / "ampc_val_screen_232k_acq.csv")
        full = pd.read_csv(
            eval_dir / "ampc_val_screen_232k.csv",
            usecols=["mean", "std_latent", "std_total"],
        )
        noise_var = float(np.median(acq.std_total**2 - acq.std_latent**2))

        mu = acq["mean"].to_numpy(float)
        sig_l = acq["std_latent"].to_numpy(float)
        sig_t = acq["std_total"].to_numpy(float)
        rho2 = sig_l**2 / sig_t**2
        target = acq["score_gibbon_log"].to_numpy(float)

        fit_idx = rng.choice(len(acq), size=min(N_FIT_ROWS, len(acq)), replace=False)
        ystar, rms = fit_ystar(
            mu[fit_idx], sig_l[fit_idx], rho2[fit_idx], target[fit_idx], rng
        )
        recon = log_gibbon(mu, sig_l, rho2, ystar)
        max_abs_err = float(np.max(np.abs(recon - target)))

        # Validation-set constants, from all 230,887 rows rather than the slice.
        mu_bar = float(full["mean"].mean())
        sig_l_bar = float(full["std_latent"].median())
        rho2_bar = float(np.median(full["std_latent"] ** 2 / full["std_total"] ** 2))
        rho2_sig_frozen = sig_l_bar**2 / (sig_l_bar**2 + noise_var)

        variants = {
            "full": log_gibbon(mu, sig_l, rho2, ystar),
            "mean_frozen": log_gibbon(np.full_like(mu, mu_bar), sig_l, rho2, ystar),
            "sigma_frozen": log_gibbon(
                mu, np.full_like(sig_l, sig_l_bar), np.full_like(rho2, rho2_sig_frozen), ystar
            ),
            "rho2_frozen": log_gibbon(mu, sig_l, np.full_like(rho2, rho2_bar), ystar),
            "rank_by_mean_only": mu,
            "rank_by_sigma_only": sig_l,
        }

        rows = {}
        for key, score in variants.items():
            if key in ("full",):
                rows[key] = {"spearman_vs_full": 1.0, "top100_overlap": 1.0}
                continue
            rows[key] = {
                "spearman_vs_full": float(spearmanr(variants["full"], score).correlation),
                "top100_overlap": top_overlap(variants["full"], score),
            }

        results[name] = {
            "run": run,
            "n_slice": int(len(acq)),
            "noise_variance_std_scale_original": noise_var,
            "ystar_recovered": ystar.tolist(),
            "ystar_fit_rms_log": rms,
            "reconstruction_max_abs_err_log": max_abs_err,
            "constants": {
                "mu_bar_full_val": mu_bar,
                "sigma_l_median_full_val": sig_l_bar,
                "rho2_median_full_val": rho2_bar,
            },
            "ablations": rows,
        }
        print(
            f"{name}: slice n={len(acq)}  noise var={noise_var:.3e}  "
            f"y* fit rms={rms:.2e}  max|recon-stored|={max_abs_err:.2e}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gibbon_drivers.json").write_text(json.dumps(results, indent=2))

    print("\nTop-100 overlap with full ranking / Spearman with full score")
    for name, res in results.items():
        line = f"{name:8s}"
        for key in ("mean_frozen", "sigma_frozen", "rho2_frozen", "rank_by_mean_only", "rank_by_sigma_only"):
            a = res["ablations"][key]
            line += f"  {key}: {a['top100_overlap']:.2f} / {a['spearman_vs_full']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
