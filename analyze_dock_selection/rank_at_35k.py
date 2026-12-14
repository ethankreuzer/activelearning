"""How far down the pool 35,000 diverse-greedy picks go at the 0.6 limit (pool as in analyze_pool.py).

The pool is two K = 1000 RTB arms of smart47 merged ("." blocked): seed 42 with log Z started at -8,
and seed 43 with it started at -6.05. Predicted pProp is the surrogate's; nothing here is docked.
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

N = 35_000
picks = np.array(LeaderPicker().LazyBitVectorPick(fps, len(fps), 0.4, N, numThreads=0))
log("picked", len(picks))
for n in (20_000, 25_000, 30_000, N):
    p = picks[:n]
    print(n, "rank", int(p[-1]) + 1, "lowest", pprop[p[-1]], "mean", pprop[p].mean(), "greedy lowest",
          pprop[n - 1], "greedy mean", pprop[:n].mean(), "scaffolds", len(set(scaffolds[p])),
          "greedy scaffolds", len(set(scaffolds[:n])))
low = pprop[picks[-1]]
print(">=4", (pprop[picks] >= 4).sum(), ">=5", (pprop[picks] >= 5).sum())
print("bands below the cutoff:", {f"{a}-{b}": int(((pprop >= a) & (pprop < min(b, low))).sum())
                                  for a, b in ((-1, 1), (1, 2), (2, 3), (3, 9))})
