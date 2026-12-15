"""Run the configured selector on the merged 200,000-molecule pool of analyze_pool.py.

    python analyze_dock_selection/try_selector.py [docks]
"""
import csv
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from pydantic import TypeAdapter

from activelearning.pool_filter import SAPoolFilter
from activelearning.selector.config import SelectorConfig
from activelearning.utils.types import Candidate

logging.basicConfig(level=logging.INFO)
REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/ampc/k_ladder_minimol_det"
pprop_of = {}
for name in ("K1000_s42_steps5000_nodot-rtb-logz-8", "K1000_s43_steps5000_nodot-rtb"):
    arm = ROOT / f"kladder_minimol-det-smart47-desalt_{name}"
    with open(arm / "generated_pool_round_0001.csv", newline="") as handle:
        smiles = [row["SMILES"] for row in csv.DictReader(handle)]
    for s, v in zip(smiles, np.load(arm / "pool_pprop_samples_round_0001.npy").ravel(), strict=True):
        pprop_of.setdefault(s, float(v))


class Predictions:
    def predicted_value(self, candidates):
        return [pprop_of[c.x] for c in candidates]

    score = predicted_value  # the real score rises with pProp, so the ranking is the same


config = yaml.safe_load((REPO / "config/ampc/refit_minimol_al.yaml").read_text())["selector"]
selector = TypeAdapter(SelectorConfig).validate_python({**config, "seed": 42}).build()
pool = SAPoolFilter(4.0)([Candidate(x=s) for s in pprop_of]).kept
docks = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
started = time.time()
picked = selector(pool, Predictions(), lambda c: [1.0] * len(c), float(docks), [], [])
print(f"{len(picked)} of {len(pool)} picked in {time.time() - started:.0f} s")
columns = selector.drain_selection_scores().pool_columns
parts, pprop = np.array(columns["selection_part"]), np.array(columns["predicted_value"])
print(Counter(parts.tolist()))
best = pprop[parts == "diverse"]
print("diverse: lowest", best.min(), "mean", best.mean(), ">=4", (best >= 4).sum(), ">=5", (best >= 5).sum())
print("all picks: mean", pprop[parts != ""].mean(), "pool >=4", (pprop >= 4).sum())
