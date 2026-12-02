"""Check the real MC-dropout MiniMol surrogate on a GPU, against ~/finetune_minimol.

    <finetune venv>/python scripts/minimol_ucb_surrogate_check.py reference
    <this venv>/python     scripts/minimol_ucb_surrogate_check.py check

Uses the molecules and reference predictions of scripts/minimol_ucb_parity.py. `reference` maps
the reference pProp passes to y with finetune_minimol's own function. Gates, fixed before the
first run: mapping within 1e-6; dropout-off pProp within 1e-3, also inside a bf16 autocast;
MC mean and SD on y no further from the reference than 1.5x the gap between two surrogate seeds
(SD ratio within 0.02); UCB = mean + kappa * SD exactly for kappa 0, 5, 10, 50; 38 live dropout
modules; nothing unfeaturized.
"""
import json, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FT = Path("/home/mila/k/kreuzere/finetune_minimol")
D = REPO / "outputs/ampc/minimol_ucb_parity"
sys.path.insert(0, str(REPO / "scripts"))
from minimol_ucb_parity import CKPT, molecules  # noqa: E402


def reference():
    sys.path.insert(0, str(FT / "src"))
    from predict_mc import to_y
    np.save(D / "ref_y.npy", to_y(np.load(D / "ref/mc.npy")))
    print("wrote", D / "ref_y.npy")


def build(**extra):
    import torch
    from pydantic import TypeAdapter
    from activelearning.runtime import RuntimeContext, bind_runtime_context
    from activelearning.surrogate.config import SurrogateConfig
    s = TypeAdapter(SurrogateConfig).validate_python(dict(
        type="MCDropoutMiniMolSurrogate", state_path=str(CKPT), package_path=str(REPO / "minimol_ampc_encoder"),
        hitrate_params=str(REPO / "ampc_hitrate_fits/fitted_params.json"),
        score_pprop_table=str(REPO / "ampc_hitrate_fits/data/ampc_full_scores_1p7b.df"), **extra)).build()
    return s


def check():
    import torch
    from activelearning.acquisition.mc_ucb import MCDropoutUCB
    from activelearning.monitoring.diagnostics import predict_pool
    from activelearning.sampler.s3gfn.sampler import _acquisition_values_and_logs
    from activelearning.utils.types import Candidate
    import dataclasses
    from activelearning.runtime import DEFAULT_RUNTIME_CONTEXT
    context = dataclasses.replace(DEFAULT_RUNTIME_CONTEXT, device=torch.device("cuda"))
    smiles = molecules()
    cands = [Candidate(x=s) for s in smiles]
    ref_off = np.load(D / "ref/eval.npy")
    ref_pprop = np.load(D / "ref/mc.npy")
    ref_y = np.load(D / "ref_y.npy")
    res, gates = {}, {}

    torch.manual_seed(1)
    s = build()
    s.bind_runtime_context(context)
    before = (torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()[1].copy())
    s.fit([])
    res["rng_kept"] = {"torch_cpu": bool(torch.equal(before[0], torch.get_rng_state())),
                       "torch_cuda": bool(torch.equal(before[1], torch.cuda.get_rng_state())),
                       "numpy": bool(np.array_equal(before[2], np.random.get_state()[1]))}
    gates["load_keeps_rng"] = all(res["rng_kept"].values())
    # Two successive calls must draw different masks, and one seed must reproduce them.
    torch.manual_seed(7); a = s.sample_training(smiles[:64]); b = s.sample_training(smiles[:64])
    torch.manual_seed(7); c = s.sample_training(smiles[:64])
    res["successive_calls_max_absdiff"] = float(np.abs(a - b).max())
    res["same_seed_max_absdiff"] = float(np.abs(a - c).max())
    gates["fresh_draws"] = res["successive_calls_max_absdiff"] > 1e-4
    gates["seed_reproduces"] = res["same_seed_max_absdiff"] <= 1e-4
    torch.manual_seed(1)
    res["live_dropout"] = s.live_dropout_modules
    gates["live_dropout"] = s.live_dropout_modules == 38
    res["mapping_max_absdiff"] = float(np.abs(s.to_y(ref_pprop) - ref_y).max())
    gates["mapping"] = res["mapping_max_absdiff"] <= 1e-6

    off = s.predict_pprop_without_dropout(smiles)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        off_autocast = s.predict_pprop_without_dropout(smiles)
    res["off_max_absdiff"] = float(np.abs(off - ref_off).max())
    res["off_autocast_max_absdiff"] = float(np.abs(off_autocast - ref_off).max())
    gates["dropout_off"] = max(res["off_max_absdiff"], res["off_autocast_max_absdiff"]) <= 1e-3

    started = time.perf_counter()
    first = s.pool_samples(smiles)
    res["pool_T100_mol_per_s"] = len(smiles) / (time.perf_counter() - started)
    torch.manual_seed(2)
    second = build()
    second.bind_runtime_context(context)
    second.fit([])
    other = second.pool_samples(smiles)

    def gap(a, b):
        return {"mean_absdiff": float(np.abs(a.mean(0) - b.mean(0)).mean()),
                "mean_bias": float((a.mean(0) - b.mean(0)).mean()),
                "sd_ratio": float(a.std(0).mean() / b.std(0).mean()),
                "sd_corr": float(np.corrcoef(a.std(0), b.std(0))[0, 1])}
    res["vs_reference"], res["between_seeds"] = gap(first, ref_y), gap(other, first)
    h, q = res["vs_reference"], res["between_seeds"]
    gates["mc_mean"] = h["mean_absdiff"] <= 1.5 * q["mean_absdiff"]
    gates["mc_sd"] = abs(h["sd_ratio"] - 1) <= 0.02 and 1 - h["sd_corr"] <= 1.5 * (1 - q["sd_corr"])

    identity = {}
    mean, latent, total = predict_pool(s, cands)
    mean, latent = np.array(mean), np.array(latent)
    for kappa in (0, 5, 10, 50):
        acq = MCDropoutUCB(kappa=kappa)
        acq.update(s)
        identity[kappa] = float(np.abs(np.array(acq.score(cands)) - (mean + kappa * latent)).max())
    res["ucb_identity_max_absdiff"] = identity
    gates["ucb_identity"] = max(identity.values()) == 0.0
    res["total_std_without_noise"] = None if total is None else "present"

    noisy = build(noise_std=0.05)
    noisy.bind_runtime_context(context)
    noisy.fit([])
    _, l2, t2 = predict_pool(noisy, cands[:100])
    res["total_std_identity"] = float(np.abs(np.array(t2) - np.sqrt(np.array(l2) ** 2 + 0.05**2)).max())
    gates["total_std"] = res["total_std_identity"] <= 1e-12

    # The sampler's own scoring path (training reward and calibration), at its batch size.
    acq = MCDropoutUCB(kappa=10)
    acq.update(s)
    _acquisition_values_and_logs(acq, cands[:64], cost_fn=None)
    started = time.perf_counter()
    for i in range(0, 1280, 64):
        values, logs = _acquisition_values_and_logs(acq, cands[i:i + 64], cost_fn=None)
    res["training_T50_batch64_mol_per_s"] = 1280 / (time.perf_counter() - started)
    gates["training_path"] = bool(np.isfinite(logs).all() and min(values) > 0)
    res["unfeaturized"] = sorted(s.unfeaturized)
    gates["featurization"] = not s.unfeaturized
    res["gates"], res["PASS"] = gates, all(gates.values())
    (D / "surrogate_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"reference": reference, "check": check}[sys.argv[1]]()
