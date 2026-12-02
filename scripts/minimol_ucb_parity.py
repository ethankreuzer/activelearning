"""Does the MC-dropout MiniMol checkpoint give the same predictions in this repo's environment?

The checkpoint was trained in ~/finetune_minimol (minimol 1.3.4, torch 2.6.0). This script runs
twice, once under each venv, on the same molecules and the same GPU:

    <finetune venv>/python  scripts/minimol_ucb_parity.py dump --code finetune --out DIR/ref
    <finetune venv>/python  scripts/minimol_ucb_parity.py dump --code finetune --out DIR/ref_rerun
    <this venv>/python      scripts/minimol_ucb_parity.py dump --code vendored --out DIR/here
    <this venv>/python      scripts/minimol_ucb_parity.py compare DIR

`--code finetune` imports trunk/head/model from ~/finetune_minimol/src; `--code vendored` imports
them from this repo's minimol_ampc_encoder package, which is what the surrogate will use.
Gates (fixed before the first run): identical dropout rates and graph keys/shapes, graph values
within 1e-5, dropout-off pProp within 1e-3, and the MC mean and SD no further from the reference
than twice the reference's own rerun.
"""
import argparse, contextlib, functools, importlib, importlib.util, json, pickle, sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FT = Path("/home/mila/k/kreuzere/finetune_minimol")
CKPT = FT / "outputs/surrogate_pprop_v1/stage2_v1/e7b59f31/seed0/final.pt"
SCREEN = FT / "data/surrogate_v1/ampc_val_screen_232k_labelled.csv"
PRIOR = REPO / "cache/ampc/exact_dkl_top_n/gp_molformer_set.smiles.txt"


def molecules(n_each=1000):
    import pandas as pd
    s = pd.read_csv(SCREEN, nrows=None)["SMILES"].iloc[::230].tolist()[:n_each]
    p = [x.strip() for x in PRIOR.read_text().splitlines() if x.strip()][:n_each]
    return s + p


def dump(code, out, T=100, B=200):
    import torch
    if code == "finetune":
        sys.path.insert(0, str(FT / "src"))
        prefix = ""
    else:
        sys.path.insert(0, str(REPO / "minimol_ampc_encoder"))
        prefix = "minimol_ampc."
    trunk_mod, head_mod, model_mod = (importlib.import_module(prefix + m)
                                      for m in ("trunk", "head", "model"))
    spec = importlib.util.spec_from_file_location("surrogate_dropout", FT / "src/surrogate_dropout.py")
    sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    a, stats = ckpt["args"], ckpt["norm_stats"]
    assert stats["strategy"] == "zscore", stats
    # This repo's scipy rejects graphium's float16 adjacency matrix; the surrogate will use the same
    # workaround as the repo's MiniMol encoders, so the check does too.
    compat = contextlib.nullcontext
    if code == "vendored":
        from activelearning.applications.molecules.minimol_encoder import (
            _graphium_float32_compatibility as compat, _minimol_molecule_transform)
    with compat():
        trunk = trunk_mod.MiniMolTrunk(accelerator="gpu")
    if code == "vendored":
        trunk.datamodule.smiles_transformer = functools.partial(
            _minimol_molecule_transform, **trunk.datamodule.featurization)
    sd.set_trunk_dropout(trunk, a["trunk_dropout"])
    head = head_mod.MLPHead(in_dim=512, hidden_dims=(a["hidden_dim"],) * a["head_layers"], out_dim=1,
                            activation=a["head_activation"], dropout=a["head_dropout"],
                            norm=None if a["head_norm"] == "none" else a["head_norm"])
    model = model_mod.MiniMolRegressor(trunk, head)
    model.load_state_dict(ckpt["model"], strict=True)
    model.cuda()

    smiles = molecules()
    trunk.datamodule.featurization_n_jobs = 0
    with compat():
        graphs = trunk.featurize_raw(smiles)
    saved = [{k: g[k].numpy() if hasattr(g[k], "numpy") else g[k] for k in sorted(g.keys())}
             for g in graphs[::10]]

    def to_pprop(x):
        return x * stats["std"] + stats["mean"]

    @torch.no_grad()
    def forward(i):
        return model(trunk.collate(graphs[i:i + B])).float().cpu().numpy().ravel()

    model.eval()
    off = to_pprop(np.concatenate([forward(i) for i in range(0, len(graphs), B)]))
    live = sd.enable_mc_dropout(model)
    mc = np.empty((T, len(graphs)), np.float32)
    for i in range(0, len(graphs), B):
        for t in range(T):
            mc[t, i:i + B] = forward(i)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "eval.npy", off)
    np.save(out / "mc.npy", to_pprop(mc))
    (out / "graphs.pkl").write_bytes(pickle.dumps(saved))
    info = {"code": code, "n": len(graphs), "T": T, "live_dropout": int(live),
            "dropout": sd.dropout_inventory(model),
            "versions": {p: version(p) for p in ("torch", "minimol", "graphium", "torch-geometric", "rdkit")},
            "gpu": torch.cuda.get_device_name(0)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "dropout"}))


def compare(root):
    runs = ("ref", "ref_rerun", "here")
    info = {r: json.loads((root / r / "info.json").read_text()) for r in runs}
    off = {r: np.load(root / r / "eval.npy") for r in runs}
    mc = {r: np.load(root / r / "mc.npy") for r in runs}
    g = {r: pickle.loads((root / r / "graphs.pkl").read_bytes()) for r in runs}
    res = {"versions": {r: info[r]["versions"] for r in ("ref", "here")},
           "live_dropout": {r: info[r]["live_dropout"] for r in runs},
           "dropout_rates_identical": info["ref"]["dropout"] == info["here"]["dropout"]}
    structure, worst = [], {}
    for x, y in zip(g["ref"], g["here"]):
        if set(x) != set(y):
            structure.append(f"keys differ: {sorted(set(x) ^ set(y))}"); continue
        for k in x:
            u, v = np.asarray(x[k]), np.asarray(y[k])
            if u.shape != v.shape:
                structure.append(f"{k}: shape {u.shape} vs {v.shape}")
            elif u.dtype.kind in "biuf":
                d = np.abs(np.nan_to_num(u.astype(float)) - np.nan_to_num(v.astype(float)))
                worst[k] = max(worst.get(k, 0.0), float(d.max()) if d.size else 0.0)
    res["graph_structure_problems"] = sorted(set(structure))[:20]
    res["graph_max_absdiff"] = worst
    for r in ("ref_rerun", "here"):
        d = np.abs(off[r] - off["ref"])
        m, mr, s, sr = mc[r].mean(0), mc["ref"].mean(0), mc[r].std(0), mc["ref"].std(0)
        res[r] = {"off_max_absdiff": float(d.max()), "off_mean_absdiff": float(d.mean()),
                  "mc_mean_absdiff": float(np.abs(m - mr).mean()), "mc_mean_bias": float((m - mr).mean()),
                  "mc_sd_ratio": float(s.mean() / sr.mean()), "mc_sd_corr": float(np.corrcoef(s, sr)[0, 1])}
    h, q = res["here"], res["ref_rerun"]
    gates = {
        "dropout_rates": res["dropout_rates_identical"] and len(set(res["live_dropout"].values())) == 1,
        "graphs": not structure and max(worst.values(), default=0) <= 1e-5,
        "dropout_off": h["off_max_absdiff"] <= 1e-3,
        "mc_mean": h["mc_mean_absdiff"] <= 2 * q["mc_mean_absdiff"] and abs(h["mc_mean_bias"]) <= max(2 * abs(q["mc_mean_bias"]), 0.005),
        "mc_sd": abs(h["mc_sd_ratio"] - 1) <= max(2 * abs(q["mc_sd_ratio"] - 1), 0.02) and 1 - h["mc_sd_corr"] <= 2 * (1 - q["mc_sd_corr"]),
    }
    res["gates"] = gates
    res["PASS"] = all(gates.values())
    (root / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dump", "compare"])
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("--code", choices=["finetune", "vendored"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    dump(a.code, a.out) if a.mode == "dump" else compare(a.root)
