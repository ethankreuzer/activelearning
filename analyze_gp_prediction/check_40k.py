"""A (the code as it runs) against C (float64 Cholesky) at the 40,000-row cap.

Reuses measure.py's molecule sets, 2,000-per-set sample, solver counters and
ground truth. No arm B and no GIBBON.
"""

import csv
import hashlib
import json
import warnings
from importlib.metadata import version

import linear_operator.utils.cholesky as linop_cholesky
import numpy as np
import torch

import measure as m

OUT = m.OUT / "results_40k"
SOURCE = m.SIZES["n40000"]
STAGE = ["setup"]
CHOLESKY: list[dict] = []  # every call on a matrix of 100 rows or more
JITTER: list[dict] = []    # every warning raised by linear_operator's Cholesky


class WarningTap:
    """Stands in for the `warnings` module inside linear_operator's Cholesky.

    Recorded here, at the source, because BoTorch's fit can consume warnings.
    """

    @staticmethod
    def warn(message, category=None, *args, **kwargs):
        JITTER.append({"stage": STAGE[0], "category": category.__name__, "text": str(message)})
        warnings.warn(message, category, *args, **kwargs)


def tap_cholesky() -> None:
    linop_cholesky.warnings = WarningTap
    inner = torch.linalg.cholesky_ex

    def wrapped(a, *args, **kwargs):
        result = inner(a, *args, **kwargs)
        if a.shape[-1] >= 100:
            CHOLESKY.append({"stage": STAGE[0], "n": a.shape[-1], "dtype": str(a.dtype),
                             "info": int(result.info.max())})
        return result

    torch.linalg.cholesky_ex = wrapped


def settings() -> dict:
    lo = m.linear_operator.settings
    f = lo.fast_computations
    return {
        "max_cholesky_size": lo.max_cholesky_size.value(),
        "fast_solves": f.solves.on(),
        "fast_covar_root": f.covar_root_decomposition.on(),
        "fast_log_prob": f.log_prob.on(),
        "fast_pred_var_outside_posterior": m.gpytorch.settings.fast_pred_var.on(),
        "cholesky_jitter_float32": lo.cholesky_jitter.value(torch.float32),
        "cholesky_max_tries": lo.cholesky_max_tries.value(),
    }


def mem() -> dict:
    return m.memory()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m.SOLVERS.install()
    tap_cholesky()
    report = {"versions": {p: version(p) for p in ("botorch", "gpytorch", "linear_operator", "torch")}}

    # Positive control: a rank-one matrix must be seen to need jitter.
    STAGE[0] = "control"
    v = torch.ones(200, 1, device="cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        linop_cholesky.psd_safe_cholesky(v @ v.T)
    report["jitter_detector_control"] = {
        "cholesky_calls": [c for c in CHOLESKY if c["stage"] == "control"],
        "warnings": [j for j in JITTER if j["stage"] == "control"],
    }
    assert report["jitter_detector_control"]["warnings"], "detector saw nothing"

    sets, _ = m.molecule_sets(None)
    subset = {
        name: np.sort(np.random.default_rng([42, i]).choice(len(values), 2000, replace=False))
        for i, (name, values) in enumerate(sets.items())
    }

    STAGE[0] = "setup"
    _, cfg, _, _ = m.process_arguments(
        [m.CONFIG, "surrogate.subset_dir=null", f"dataset.initial_data.path={SOURCE}"]
    )
    assert cfg.runtime.precision == 32 and cfg.runtime.seed == 42
    m.set_global_seed(cfg.runtime.seed)
    dataset, surrogate = cfg.dataset.build(), cfg.surrogate.build()
    context = cfg.runtime.build(logger=None)
    m.bind_runtime_context([dataset, surrogate], context)
    observations = list(dataset.get_observations_iterable())
    feats = {
        name: surrogate._encoder.encode(
            [values[i] for i in subset[name]], device=torch.device("cpu")
        ).float()
        for name, values in sets.items()
    }
    report["settings"] = settings()

    STAGE[0] = "fit"
    m.SOLVERS.drain()
    torch.cuda.reset_peak_memory_stats()
    started = m.sync_time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surrogate.fit(observations)
    report["fit"] = {
        "seconds": m.sync_time() - started, "memory": mem(),
        "solver_calls": m.SOLVERS.drain(),
        "warnings_seen_outside": sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught}),
    }

    # The exact 40,000 rows the selector chose.
    chosen = surrogate.last_subset.indices
    train_X, train_y = surrogate.get_train_data()
    assert train_X.shape[0] == len(chosen) == 40_000 and train_X.dtype == torch.float32
    train_csv = OUT / "train_40000.csv"
    with train_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["SMILE", "y", "fidelity", "source_row"])
        for i in chosen:
            o = observations[i]
            writer.writerow([o.x, repr(float(o.y)), o.fidelity, i])
    report["training_set"] = {
        "source": SOURCE, "source_rows": len(observations),
        "source_sha256": hashlib.sha256(open(SOURCE, "rb").read()).hexdigest(),
        "file": str(train_csv), "rows": len(chosen),
        "sha256": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
        "hits_kept": sum(observations[i].y >= cfg.surrogate.training_subset.keep_above for i in chosen),
        "selector": surrogate.get_resolved_settings()["training_subset"],
    }

    # Arm A, exactly as the code predicts: no settings context of our own.
    STAGE[0] = "A_prediction"
    m.reset_model(surrogate)
    torch.cuda.reset_peak_memory_stats()
    A = {"baseline_allocated_gib": torch.cuda.memory_allocated() / m.GIB, "settings": settings()}
    store = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, matrix in feats.items():
            out = surrogate.predict_encoded(matrix, observation_noise=False, chunk_size=m.CHUNK)
            store[f"{name}/mean"] = out["mean"].double().numpy()
            store[f"{name}/std"] = out["std"].double().numpy()
    strategy = surrogate.get_model().prediction_strategy
    A["covar_cache_shape"] = list(strategy.covar_cache.shape)
    mean_cache = strategy.mean_cache.detach().double().cpu()
    A["memory"] = mem()
    A["solver_calls"] = m.SOLVERS.drain()
    A["warnings_seen_outside"] = sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught})
    report["A"] = A
    np.savez_compressed(OUT / "A.npz", **store, **{f"{n}/index": v for n, v in subset.items()})
    (OUT / "report.json").write_text(json.dumps(report, indent=1))

    STAGE[0] = "C"
    del strategy
    m.reset_model(surrogate)
    torch.cuda.reset_peak_memory_stats()
    everything = {name: np.arange(2000) for name in feats}
    report["C"], truth = m.ground_truth(surrogate, feats, everything, {"A": mean_cache})
    report["C"]["memory"] = mem()
    report["C"]["solver_calls"] = m.SOLVERS.drain()
    np.savez_compressed(OUT / "C.npz", **truth)

    report["cholesky_calls"] = {}
    for c in CHOLESKY:
        key = f"{c['stage']} n={c['n']} {c['dtype']} info={c['info']}"
        report["cholesky_calls"][key] = report["cholesky_calls"].get(key, 0) + 1
    report["jitter_warnings"] = JITTER

    report["comparison"] = {}
    for name in feats:
        z = np.abs(store[f"{name}/mean"] - truth[f"{name}/mean"]) / truth[f"{name}/std"]
        ratio = store[f"{name}/std"] / truth[f"{name}/std"]
        bad_mean, bad_std = ~(z < 0.01), ~(np.abs(ratio - 1.0) <= 0.001)
        report["comparison"][name] = {
            "n": len(z),
            "mean_shift_over_C_std": {"median": float(np.median(z)), "p95": float(np.percentile(z, 95)), "max": float(z.max())},
            "std_A_over_C": dict(zip(("min", "p5", "median", "p95", "max"),
                                     map(float, np.percentile(ratio, [0, 5, 50, 95, 100])))),
            "mean_abs_diff_y_units_max": float(np.abs(store[f"{name}/mean"] - truth[f"{name}/mean"]).max()),
            "C_std_range": [float(truth[f"{name}/std"].min()), float(truth[f"{name}/std"].max())],
            "fail_mean": int(bad_mean.sum()), "fail_std": int(bad_std.sum()),
            "fail_either": int((bad_mean | bad_std).sum()),
        }
    report["passes"] = all(v["fail_either"] == 0 for v in report["comparison"].values())
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print("REPORT_BEGIN")
    print(json.dumps(report, indent=1))
    print("REPORT_END")


if __name__ == "__main__":
    main()
