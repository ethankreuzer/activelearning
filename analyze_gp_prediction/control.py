"""Positive control for measure.py's solver counters, on the 20k GP.

A: as the code runs. B: max_cholesky_size(100_000). F: GPyTorch's own defaults
forced back on (fast_computations on, limit 800), which the AL loop never uses.
"""

import json
from contextlib import nullcontext

import linear_operator.settings as lo
import numpy as np
import torch

import measure as m

S = m.SOLVERS
S.install()
smiles = m.load_prior_smiles(m.PRIOR)
rows = np.sort(np.random.default_rng(42).choice(len(smiles), 2000, replace=False))


def live():
    f = lo.fast_computations
    return {
        "max_cholesky_size": lo.max_cholesky_size.value(),
        "fast_solves": f.solves.on(),
        "fast_covar_root": f.covar_root_decomposition.on(),
        "fast_log_prob": f.log_prob.on(),
    }


def forced():
    outer = lo.fast_computations(covar_root_decomposition=True, log_prob=True, solves=True)

    class Both:
        def __enter__(self):
            self.inner = lo.max_cholesky_size(800)
            outer.__enter__()
            self.inner.__enter__()

        def __exit__(self, *e):
            self.inner.__exit__(*e)
            outer.__exit__(*e)

    return Both()


_, cfg, _, _ = m.process_arguments([m.CONFIG, "surrogate.subset_dir=null"])
m.set_global_seed(cfg.runtime.seed)
dataset, surrogate = cfg.dataset.build(), cfg.surrogate.build()
context = cfg.runtime.build(logger=None)
m.bind_runtime_context([dataset, surrogate], context)
features = surrogate._encoder.encode([smiles[i] for i in rows], device=torch.device("cpu"))
SOLVERS_in_fit = None
S.drain()
surrogate.fit(list(dataset.get_observations_iterable()))
report = {"settings_outside_arms": live(), "solver_calls_in_fit": S.drain(), "arms": {}}
out = {}
for name, ctx in (("A", nullcontext), ("B", lambda: m.arm_context("B")), ("F", forced)):
    m.reset_model(surrogate)
    torch.manual_seed(42)
    S.drain()
    with ctx():
        settings = live()
        p = surrogate.predict_encoded(features, observation_noise=False, chunk_size=64)
        cache = list(surrogate.get_model().prediction_strategy.covar_cache.shape)
    out[name] = {k: v.double().numpy() for k, v in p.items()}
    report["arms"][name] = {"settings": settings, "covar_cache_shape": cache, "solver_calls": S.drain()}
for name in ("B", "F"):
    z = np.abs(out[name]["mean"] - out["A"]["mean"]) / out["A"]["std"]
    ratio = out[name]["std"] / out["A"]["std"]
    report[f"{name}_vs_A"] = {
        "mean_shift_over_A_std_p50_p95_max": [float(np.percentile(z, q)) for q in (50, 95, 100)],
        "std_ratio_min_p5_p50_p95_max": [float(np.percentile(ratio, q)) for q in (0, 5, 50, 95, 100)],
    }
(m.OUT / "control.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
