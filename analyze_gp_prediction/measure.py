"""Do GPyTorch's approximate predictions matter for the AL loop's exact GP?

Arms, on one fitted GP per training size:
  A  what the code does (predictions under library defaults)
  B  every prediction under gpytorch.settings.max_cholesky_size(100_000)
  C  float64 Cholesky written here, from the fitted hyperparameters and transforms

Run through Slurm only: sbatch analyze_gp_prediction/job.sh
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
import warnings
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import gpytorch
import linear_operator
import numpy as np
import torch
from scipy.stats import spearmanr

from activelearning.acquisition.botorch.log_space_gibbon import (
    information_gain_keeping_log,
)
from activelearning.main import process_arguments
from activelearning.runtime import bind_runtime_context
from activelearning.sampler.reward_calibration import (
    derive_reward_scale,
    load_prior_smiles,
    log_scores_from_values,
)
from activelearning.utils.seeding import set_global_seed

OUT = Path("analyze_gp_prediction")
CONFIG = "config/ampc/subset_fixed_gp.yaml"
SIZES = {
    "n20000": "data/ampc_svgpscale_20000.csv",
    # The config's own StratifiedFPS selector cuts this to 40,000 inside fit().
    "n40000": "data/ampc_svgpscale_50000.csv",
}
PRIOR = "cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt"
LABELLED = "data/ampc_val_screen_232k_labelled.csv"
POLICY = {
    f"policy_s{s}": f"outputs/ampc/k_ladder/kladder_exactgp_K250_s{s}_steps5000/"
    "artifacts/acquisition/general/round_0001/scored_samples.csv"
    for s in (42, 44)
}
SEEDS = [42, 43, 44, 45, 46, 47]
CHUNK = 64
GIB = 1024**3


# ------------------------------------------------------------- solver evidence
class SolverLog:
    """Count the large linear-algebra calls made while an arm runs."""

    def __init__(self) -> None:
        self.calls: Counter = Counter()

    def install(self) -> None:
        cg = linear_operator.utils.linear_cg
        lanczos = linear_operator.utils.lanczos.lanczos_tridiag
        chol = torch.linalg.cholesky_ex

        def cg_wrapped(matmul_closure, rhs, *args, **kwargs):
            mvms = [0]

            def counted(x):
                mvms[0] += 1
                return matmul_closure(x)

            closure = matmul_closure if torch.is_tensor(matmul_closure) else counted
            out = cg(closure, rhs, *args, **kwargs)
            if rhs.shape[0] >= 1000:
                tol = linear_operator.settings.cg_tolerance.value()
                self.calls[
                    f"linear_cg n={rhs.shape[0]} rhs_cols={rhs.shape[-1]} "
                    f"tol={tol} matvecs={mvms[0]}"
                ] += 1
            return out

        def lanczos_wrapped(*args, **kwargs):
            shape = kwargs.get("matrix_shape")
            if shape is not None and shape[-1] >= 1000:
                self.calls[f"lanczos_tridiag n={shape[-1]} max_iter={args[1]}"] += 1
            return lanczos(*args, **kwargs)

        def chol_wrapped(a, *args, **kwargs):
            if a.shape[-1] >= 1000:
                self.calls[f"cholesky_ex n={a.shape[-1]} {a.dtype}"] += 1
            return chol(a, *args, **kwargs)

        linear_operator.utils.linear_cg = cg_wrapped
        linear_operator.utils.lanczos.lanczos_tridiag = lanczos_wrapped
        torch.linalg.cholesky_ex = chol_wrapped

    def drain(self) -> dict[str, int]:
        out, self.calls = dict(self.calls), Counter()
        return out


SOLVERS = SolverLog()


def sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# ------------------------------------------------------------------- molecules
def read_column(path: str, column: str) -> list[str]:
    with open(path, newline="") as handle:
        return [row[column] for row in csv.DictReader(handle)]


def molecule_sets(limit: int | None) -> tuple[dict[str, list[str]], np.ndarray]:
    labelled = list(csv.DictReader(open(LABELLED, newline="")))
    rows = np.sort(
        np.random.default_rng(42).choice(len(labelled), 20_000, replace=False)
    )
    sets = {"calibration": load_prior_smiles(PRIOR)}
    sets.update({name: read_column(path, "x") for name, path in POLICY.items()})
    sets["labelled"] = [labelled[i]["SMILES"] for i in rows]
    y = np.array([float(labelled[i]["y"]) for i in rows])
    if limit:  # smoke test only
        sets = {name: values[:limit] for name, values in sets.items()}
        y = y[:limit]
    return sets, y


# ----------------------------------------------------------------- arms A and B
def arm_context(arm: str):
    return gpytorch.settings.max_cholesky_size(100_000) if arm == "B" else nullcontext()


def reset_model(surrogate) -> None:
    model = surrogate.get_model()
    model.eval()
    model.prediction_strategy = None
    gc.collect()
    torch.cuda.empty_cache()


def memory() -> dict[str, float]:
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }


def score(acq, features: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Value and unclipped log GIBBON, as score_with_log does, on encoded rows."""
    logs: list[torch.Tensor] = []
    acqf = acq._botorch_acqf
    acqf._compute_information_gain = MethodType(
        information_gain_keeping_log(logs), acqf
    )
    try:
        values = acq.score_encoded(features, chunk_size=CHUNK)
    finally:
        del acqf._compute_information_gain
    log = torch.cat([v.reshape(-1).cpu() for v in logs]).numpy()
    return np.array(values, dtype=np.float64), log.astype(np.float64)


def run_arm(arm, prime_seed, cfg, context, surrogate, observations, feats,
            seeds, store, record):
    """Run one arm entirely inside its settings, on a freshly built cache."""
    reset_model(surrogate)
    torch.cuda.reset_peak_memory_stats()
    record["baseline_allocated_gib"] = torch.cuda.memory_allocated() / GIB
    SOLVERS.drain()
    with warnings.catch_warnings(record=True) as caught, arm_context(arm):
        warnings.simplefilter("always")
        record["max_cholesky_size_in_arm"] = (
            linear_operator.settings.max_cholesky_size.value()
        )
        # First prediction: builds the mean and variance caches.
        torch.manual_seed(prime_seed)
        probe = feats["calibration"][:CHUNK]
        started = sync_time()
        surrogate.predict_encoded(probe, observation_noise=False)
        record["first_prediction_s"] = sync_time() - started
        record["first_prediction_mem"] = memory()
        strategy = surrogate.get_model().prediction_strategy
        record["covar_cache_shape"] = list(strategy.covar_cache.shape)
        mean_cache = strategy.mean_cache.detach().double().cpu()
        record["solver_calls_first_prediction"] = SOLVERS.drain()

        # Latent moments of every molecule.
        for name, matrix in feats.items():
            out = surrogate.predict_encoded(
                matrix, observation_noise=False, chunk_size=CHUNK
            )
            store[f"{name}/mean"] = out["mean"].double().numpy()
            store[f"{name}/std"] = out["std"].double().numpy()
        total = surrogate.predict_encoded(
            feats["labelled"], observation_noise=True, chunk_size=CHUNK
        )
        store["labelled/total_std"] = total["std"].double().numpy()
        say(f"  arm {arm}: latent predictions done")

        record["seeds"] = {}
        for seed in seeds:
            acq = cfg.acquisition.build()
            bind_runtime_context([acq], context)
            # Seeded immediately before update, with the caches already built,
            # so every arm draws the same uniforms for its max values.
            torch.manual_seed(seed)
            state = torch.cuda.get_rng_state()
            probe_draw = torch.rand(8, device="cuda").tolist()
            torch.cuda.set_rng_state(state)
            started = sync_time()
            acq.update(surrogate, observations)
            per_seed = {
                "update_s": sync_time() - started,
                "rng_probe_before_update": probe_draw,
                "cpu_rng_sum_after_update": int(torch.get_rng_state().sum()),
                "state": acq.get_state_dict(),
                "score_s": {},
            }
            for name, matrix in feats.items():
                started = sync_time()
                values, logs = score(acq, matrix)
                per_seed["score_s"][name] = sync_time() - started
                store[f"{name}/log_gibbon/{seed}"] = logs
                if name == "calibration":
                    store[f"calibration/value/{seed}"] = values
            record["seeds"][str(seed)] = per_seed
            say(f"  arm {arm} seed {seed}: GIBBON done")
            del acq
        record["mem_total"] = memory()
    record["solver_calls_after_first_prediction"] = SOLVERS.drain()
    record["warnings"] = dict(
        Counter(f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught)
    )
    reset_model(surrogate)
    return mean_cache


# ------------------------------------------------------------------------ arm C
def ground_truth(surrogate, feats, subset, mean_caches) -> tuple[dict, dict]:
    """float64 Cholesky with no GPyTorch or linear_operator solver."""
    model = surrogate.get_model()
    reset_model(surrogate)
    raw_X, raw_y = surrogate.get_train_data()
    device = torch.device("cuda")
    double = lambda t: t.detach().to(device=device, dtype=torch.float64)
    offset = double(model.input_transform.offset).reshape(1, -1)
    coefficient = double(model.input_transform.coefficient).reshape(1, -1)
    y_mean = float(model.outcome_transform.means.reshape(-1)[0])
    y_std = float(model.outcome_transform.stdvs.reshape(-1)[0])
    lengthscale = float(model.covar_module.base_kernel.lengthscale.reshape(-1)[0])
    outputscale = float(model.covar_module.outputscale)
    noise = float(model.likelihood.noise.reshape(-1)[0])
    constant = float(model.mean_module.constant)
    assert model.covar_module.base_kernel.nu == 2.5

    def matern(a, b):
        out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float64, device=device)
        b2 = (b * b).sum(1)
        for start in range(0, a.shape[0], 2048):
            block = a[start : start + 2048]
            r2 = (block * block).sum(1)[:, None] + b2[None, :] - 2.0 * block @ b.T
            r = r2.clamp_min_(0.0).sqrt_().div_(lengthscale)
            poly = 1.0 + math.sqrt(5.0) * r + (5.0 / 3.0) * r * r
            out[start : start + 2048] = outputscale * poly * torch.exp(-math.sqrt(5.0) * r)
            del r2, r, poly
        return out

    X = (double(raw_X) - offset) / coefficient
    # Centring both sides leaves distances unchanged and limits cancellation.
    centre = X.mean(0, keepdim=True)
    X = X - centre
    residual = (double(raw_y).reshape(-1) - y_mean) / y_std - constant

    with torch.no_grad():
        info = {
            "lengthscale": lengthscale, "outputscale": outputscale, "noise": noise,
            "mean_constant_standardized": constant, "y_mean": y_mean, "y_std": y_std,
        }
        raw32 = (raw_X[:300] - model.input_transform.offset.reshape(1, -1)) / (
            model.input_transform.coefficient.reshape(1, -1)
        )
        library = model.covar_module(raw32.to(device)).to_dense().double()
        info["kernel_max_abs_diff_vs_gpytorch_float32"] = float(
            (matern(X[:300], X[:300]) - library).abs().max()
        )

        A = matern(X, X)
        A.diagonal().add_(noise)
        L, status = torch.linalg.cholesky_ex(A)
        assert int(status) == 0, "float64 Cholesky failed"
        alpha = torch.cholesky_solve(residual[:, None], L)[:, 0]
        info["relative_residual"] = {
            "C": float((A @ alpha - residual).norm() / residual.norm())
        }
        for arm, cache in mean_caches.items():
            a = cache.to(device).reshape(-1)
            info["relative_residual"][arm] = float(
                (A @ a - residual).norm() / residual.norm()
            )
        del A
        torch.cuda.empty_cache()

        out = {}
        for name, matrix in feats.items():
            rows = matrix[torch.from_numpy(subset[name])]
            Z = (double(rows) - offset) / coefficient - centre
            means, stds = [], []
            for start in range(0, Z.shape[0], 500):
                k = matern(Z[start : start + 500], X)
                means.append(constant + k @ alpha)
                v = torch.linalg.solve_triangular(L, k.T, upper=False)
                latent = outputscale - (v * v).sum(0)
                assert float(latent.min()) > 0.0
                stds.append(latent.sqrt())
                del k, v
            out[f"{name}/mean"] = (torch.cat(means) * y_std + y_mean).cpu().numpy()
            out[f"{name}/std"] = (torch.cat(stds) * y_std).cpu().numpy()
        out["labelled/total_std"] = np.sqrt(out["labelled/std"] ** 2 + noise * y_std**2)
        del L, alpha, X
    torch.cuda.empty_cache()
    return info, out


# -------------------------------------------------------------------- summaries
def quantiles(x, qs) -> dict[str, float]:
    out = {f"p{q}": float(np.percentile(x, q)) for q in qs}
    out.update(min=float(np.min(x)), max=float(np.max(x)))
    return out


def top(x: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-x, kind="stable")[:k]


def ranking(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    out = {"spearman": float(spearmanr(a, b).statistic)}
    for k in (100, 1000, 5000):
        if k < len(a):
            out[f"top{k}"] = len(np.intersect1d(top(a, k), top(b, k))) / k
    return out


def spread(rows: list[dict]) -> dict:
    return {
        key: {
            "mean": float(np.mean([r[key] for r in rows])),
            "min": float(min(r[key] for r in rows)),
            "max": float(max(r[key] for r in rows)),
            "n": len(rows),
        }
        for key in rows[0]
    }


def moments(x: dict, ref: dict, name: str, idx=None) -> dict:
    pick = (lambda v: v) if idx is None else (lambda v: v[idx])
    shift = np.abs(pick(x[f"{name}/mean"]) - ref[f"{name}/mean"])
    z = shift / ref[f"{name}/std"]
    ratio = pick(x[f"{name}/std"]) / ref[f"{name}/std"]
    return {
        "mean_shift_over_ref_std": quantiles(z, (50, 95)),
        "mean_shift_y_units": quantiles(shift, (50, 95)),
        "std_ratio": quantiles(ratio, (5, 50, 95)),
    }


def prediction_error(store: dict, y: np.ndarray, idx=None) -> dict:
    pick = (lambda v: v) if idx is None else (lambda v: v[idx])
    mean, total = pick(store["labelled/mean"]), pick(store["labelled/total_std"])
    truth = pick(y)
    nll = 0.5 * np.log(2 * np.pi * total**2) + 0.5 * ((truth - mean) / total) ** 2
    cut = np.sort(truth)[-max(1, len(truth) // 100)]
    out = {}
    for label, mask in (("all", np.ones(len(truth), bool)), ("top1pct", truth >= cut)):
        out[label] = {
            "n": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean((mean[mask] - truth[mask]) ** 2))),
            "nll": float(np.mean(nll[mask])),
        }
    return out


def reward(store: dict, seed: int, k: float, floor_percentile: float):
    logs = log_scores_from_values(store[f"calibration/value/{seed}"])
    scale = derive_reward_scale(logs, k, floor_percentile=floor_percentile)
    r = scale.beta * np.maximum(np.array(logs), scale.floor)
    return scale, r


def reward_compare(a, b) -> dict:
    (sa, ra), (sb, rb) = a, b
    out = ranking(ra, rb)
    out["abs_reward_diff_p50"] = float(np.median(np.abs(ra - rb)))
    out["abs_reward_diff_p95"] = float(np.percentile(np.abs(ra - rb), 95))
    rank_a = np.argsort(np.argsort(-ra, kind="stable"), kind="stable") + 1
    rank_b = np.argsort(np.argsort(-rb, kind="stable"), kind="stable") + 1
    for k in (100, 1000):
        if k < len(ra):
            for label, mine, other, r_mine, r_other in (
                ("first", ra, rank_b, ra, rb),
                ("second", rb, rank_a, rb, ra),
            ):
                chosen = top(mine, k)
                out[f"{label}_top{k}_median_rank_in_other"] = float(np.median(other[chosen]))
                out[f"{label}_top{k}_worst_rank_in_other"] = float(np.max(other[chosen]))
                out[f"{label}_top{k}_mean_own_minus_other_reward"] = float(
                    np.mean(r_mine[chosen] - r_other[chosen])
                )
    return out


def summarise(arms, truth, subset, sets, y, seeds, calibration) -> dict:
    A, B = arms["A"], arms["B"]
    result = {"latent_A_vs_B": {}, "vs_C": {}, "gibbon": {}}
    for name in sets:
        result["latent_A_vs_B"][name] = moments(A, B, name)
        result["vs_C"][name] = {
            arm: moments(arms[arm], truth, name, subset[name]) for arm in ("A", "B")
        }
        g = lambda arm, s: arms[arm][f"{name}/log_gibbon/{s}"]
        entry = {
            "A_vs_B_same_seed_42": ranking(g("A", 42), g("B", 42)),
            "A_vs_B_same_seed_all": spread([ranking(g("A", s), g("B", s)) for s in seeds]),
            "B42_vs_B_other_seed": spread(
                [ranking(g("B", 42), g("B", s)) for s in seeds if s != 42]
            ),
            "B_all_seed_pairs": spread(
                [ranking(g("B", s), g("B", t)) for i, s in enumerate(seeds) for t in seeds[i + 1 :]]
            ),
            "A_rebuilt_cache_vs_A_seed42": ranking(g("A", 42), g("A2", 42)),
        }
        result["gibbon"][name] = entry
    result["latent_A_rebuilt_vs_A"] = {n: moments(arms["A2"], A, n) for n in sets}

    pooled = {}
    for arm in ("A", "B"):
        merged = {
            f"all/{key}": np.concatenate([arms[arm][f"{n}/{key}"][subset[n]] for n in sets])
            for key in ("mean", "std")
        }
        reference = {
            f"all/{key}": np.concatenate([truth[f"{n}/{key}"] for n in sets])
            for key in ("mean", "std")
        }
        pooled[arm] = moments(merged, reference, "all")
    result["vs_C"]["pooled"] = pooled

    result["labelled_error"] = {
        "A": prediction_error(A, y),
        "B": prediction_error(B, y),
        "on_C_subset": {
            "A": prediction_error(A, y, subset["labelled"]),
            "B": prediction_error(B, y, subset["labelled"]),
            "C": prediction_error(truth, y[subset["labelled"]]),
        },
    }

    if calibration is not None:
        k, pct = calibration
        scaled = {(arm, s): reward(arms[arm], s, k, pct) for arm in ("A", "B") for s in seeds}
        result["calibration"] = {
            "per_arm_seed": {
                f"{arm}/{s}": {
                    "beta": sc.beta, "floor": sc.floor, "median": sc.median,
                    "p99": sc.p99, "spread": sc.spread,
                    "n_at_floor": int(np.sum(r <= sc.beta * sc.floor)),
                }
                for (arm, s), (sc, r) in scaled.items()
            },
            "reward_A_vs_B_seed42": reward_compare(scaled["A", 42], scaled["B", 42]),
            "reward_A_vs_B_same_seed_all": spread(
                [reward_compare(scaled["A", s], scaled["B", s]) for s in seeds]
            ),
            "reward_B42_vs_B_other_seed": spread(
                [reward_compare(scaled["B", 42], scaled["B", s]) for s in seeds if s != 42]
            ),
        }
    return result


# ------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny sets, 20k only")
    args = parser.parse_args()
    assert torch.cuda.is_available()
    out_dir = OUT / ("smoke" if args.smoke else "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:2] if args.smoke else SEEDS
    limit = 400 if args.smoke else None
    per_set = 100 if args.smoke else 2000

    SOLVERS.install()
    sets, y = molecule_sets(limit)
    subset = {
        name: np.sort(
            np.random.default_rng([42, i]).choice(len(v), min(per_set, len(v)), replace=False)
        )
        for i, (name, v) in enumerate(sets.items())
    }
    say("molecule sets:", {k: len(v) for k, v in sets.items()})
    feats = None

    for size_name, path in SIZES.items():
        if args.smoke and size_name != "n20000":
            continue
        say(f"=== {size_name}: {path}")
        _, cfg, _, _ = process_arguments(
            [CONFIG, "surrogate.subset_dir=null", f"dataset.initial_data.path={path}"]
        )
        assert cfg.runtime.precision == 32 and cfg.runtime.seed == 42
        set_global_seed(cfg.runtime.seed)
        dataset = cfg.dataset.build()
        surrogate = cfg.surrogate.build()
        context = cfg.runtime.build(logger=None)
        bind_runtime_context([dataset, surrogate], context)
        observations = list(dataset.get_observations_iterable())

        if feats is None:
            started = time.perf_counter()
            feats = {
                name: surrogate._encoder.encode(values, device=torch.device("cpu")).float()
                for name, values in sets.items()
            }
            say(f"encoded all sets in {time.perf_counter() - started:.0f} s")

        torch.cuda.reset_peak_memory_stats()
        started = sync_time()
        surrogate.fit(observations)
        run = {
            "dataset": path,
            "archive_rows": len(observations),
            "fit_s": sync_time() - started,
            "fit_mem": memory(),
            "n_train": int(surrogate.get_train_data()[0].shape[0]),
            "dtype": str(surrogate.get_train_data()[0].dtype),
            "gpu": torch.cuda.get_device_name(0),
            "versions": {
                "torch": torch.__version__,
                "gpytorch": gpytorch.__version__,
                "linear_operator": linear_operator.__version__,
            },
            "subset_encoding_note": "features encoded once and shared by every arm",
            "arms": {},
        }
        say(f"fitted n={run['n_train']} from {len(observations)} in {run['fit_s']:.0f} s")
        if surrogate.last_subset is not None:
            np.save(out_dir / f"{size_name}_train_indices.npy",
                    np.array(surrogate.last_subset.indices))

        stores, caches = {}, {}
        # A2 rebuilds A's caches from another seed: how much A varies by itself.
        for label, arm, prime, arm_seeds in (
            ("A", "A", 42, seeds), ("B", "B", 42, seeds), ("A2", "A", 1042, [42]),
        ):
            stores[label], run["arms"][label] = {}, {}
            caches[label] = run_arm(
                arm, prime, cfg, context, surrogate, observations, feats,
                arm_seeds, stores[label], run["arms"][label],
            )
            np.savez_compressed(out_dir / f"{size_name}_{label}.npz", **stores[label])
            (out_dir / f"{size_name}_run.json").write_text(json.dumps(run, indent=1))

        say("arm C")
        run["C"], truth = ground_truth(surrogate, feats, subset, caches)
        np.savez_compressed(out_dir / f"{size_name}_C.npz", **truth,
                            **{f"{n}/index": v for n, v in subset.items()})
        (out_dir / f"{size_name}_run.json").write_text(json.dumps(run, indent=1))

        settings = cfg.sampler.reward_calibration
        calibration = None if args.smoke else (settings.k, settings.floor_percentile)
        summary = summarise(stores, truth, subset, list(sets), y, seeds, calibration)
        (out_dir / f"{size_name}_summary.json").write_text(json.dumps(summary, indent=1))
        say(f"{size_name} done")
        del surrogate, dataset, stores, caches, truth
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
