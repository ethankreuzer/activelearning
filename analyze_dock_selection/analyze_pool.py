"""What a 200,000-molecule pool looks like to a dock-set selector, and what diversity costs.

The pool is two K = 1000 RTB arms of smart47 merged ("." blocked): seed 42 with log Z started at -8,
and seed 43 with it started at -6.05. Predicted pProp is the surrogate's; nothing here is docked.
Writes the tables as JSON and the per-molecule values as pool.npz, beside this file.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.SimDivFilters.rdSimDivPickers import LeaderPicker

from activelearning.sampler.s3gfn.synthesizability import SAScoreSynthesizability

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "outputs/ampc/k_ladder_minimol_det"
ARMS = ("K1000_s42_steps5000_nodot-rtb-logz-8", "K1000_s43_steps5000_nodot-rtb")
BANDS = ((-1, 1), (1, 2), (2, 3), (3, 3.5), (3.5, 4), (4, 4.5), (4.5, 5), (5, 9))
DOCKS = (1_000, 5_000, 10_000, 20_000)
LIMITS = (1.0, 0.7, 0.6, 0.5, 0.4, 0.35)
rng = np.random.default_rng(0)
started = time.time()


def log(*args):
    print(f"[{time.time() - started:6.0f}s]", *args, flush=True)


pprop_of, sources = {}, {}
for source, name in enumerate(ARMS):
    path = ROOT / f"kladder_minimol-det-smart47-desalt_{name}"
    with open(path / "generated_pool_round_0001.csv", newline="") as handle:
        smiles = [row["SMILES"] for row in csv.DictReader(handle)]
    values = np.load(path / "pool_pprop_samples_round_0001.npy").ravel()
    assert len(smiles) == len(values) == 100_000
    for s, v in zip(smiles, values):
        pprop_of.setdefault(s, float(v))
        sources.setdefault(s, source)
smiles = list(pprop_of)
pprop = np.array([pprop_of[s] for s in smiles])
log("merged", len(smiles))

scorer = SAScoreSynthesizability(threshold=4.0)
ok = np.array(scorer.classify_batch(smiles))
by_band_sa = {f"{a}-{b}": float(ok[(pprop >= a) & (pprop < b)].mean()) for a, b in BANDS}
log("SA < 4:", ok.mean(), by_band_sa)
order = np.argsort(-pprop, kind="stable")
order = order[ok[order]]
smiles = [smiles[i] for i in order]
pprop = pprop[order]

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps, scaffolds = [], []
for s in smiles:
    mol = Chem.MolFromSmiles(s)
    fps.append(generator.GetFingerprint(mol))
    scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
scaffolds = np.array(scaffolds)
log("fingerprints", len(fps))

out = {"n": len(fps), "sa_pass": float(ok.mean()), "sa_pass_by_band": by_band_sa,
       "quantiles": {q: float(np.percentile(pprop, q)) for q in (1, 5, 25, 50, 75, 90, 95, 99, 99.9)},
       "pprop_at_rank": {r: float(pprop[r - 1]) for r in (100, 1000, 3500, 5000, 7000, 10000, 14000, 20000, 50000)},
       "max": float(pprop[0])}


def nearest(indices, n=1000):
    """Median similarity to the nearest other molecule of a set, over n of its members."""
    indices = np.asarray(indices)
    probe = rng.choice(len(indices), min(n, len(indices)), replace=False)
    members = [fps[i] for i in indices]
    best = []
    for p in probe:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(members[p], members))
        sims[p] = -1
        best.append(sims.max())
    best = np.array(best)
    return {"median": float(np.median(best)), "share_over_0.6": float((best > 0.6).mean())}


def same_size(indices, size=2000):
    """Diversity at one set size, since both measures depend on how many molecules there are."""
    chosen = rng.choice(indices, size, replace=False) if len(indices) > size else np.asarray(indices)
    return {"n": len(chosen), "nearest": nearest(chosen),
            "scaffolds_per_100": 100 * len(set(scaffolds[chosen])) / len(chosen)}


out["bands"] = {}
for a, b in BANDS:
    indices = np.flatnonzero((pprop >= a) & (pprop < b))
    out["bands"][f"{a}-{b}"] = {"count": len(indices), "share": len(indices) / len(pprop),
                                "sample": same_size(indices) if len(indices) > 50 else None}
    log("band", a, b, out["bands"][f"{a}-{b}"])
json.dump(out, open(HERE / "pool_summary.json", "w"), indent=1)

out["selection"] = []
picker = LeaderPicker()
for limit in LIMITS:
    if limit == 1.0:
        picks = np.arange(DOCKS[-1])
    else:
        # Visits the molecules in order, best first, and drops those within the limit of a pick.
        picks = np.array(picker.LazyBitVectorPick(fps, len(fps), 1 - limit, DOCKS[-1]))
    for n in DOCKS:
        p = picks[:n]
        row = {"limit": limit, "docks": n, "picked": len(p), "depth": int(p[-1]) + 1,
               "lowest": float(pprop[p[-1]]), "mean": float(pprop[p].mean()),
               "at_least_4": int((pprop[p] >= 4).sum()), "at_least_5": int((pprop[p] >= 5).sum()),
               "scaffolds": len(set(scaffolds[p])), "nearest": nearest(p),
               "complete": len(p) == n}
        out["selection"].append(row)
        log(row)
json.dump(out, open(HERE / "pool_summary.json", "w"), indent=1)
np.savez_compressed(HERE / "pool.npz", pprop=pprop)
log("done")
