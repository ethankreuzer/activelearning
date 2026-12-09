"""Table 4.2.4.2: does kappa = 2's screen advantage survive a moving surrogate?

Three rounds of 10,000 picks from the 230,887-molecule labelled screen, true labels standing in
for docking, the surrogate refit from scratch each round on the 300k training set plus every pick
so far. Two seeds per kappa, kappa = 0 against kappa = 2, both scored on pProp.

Reads `finetune_minimol/outputs/kappa_replay_pprop/kappa*/seed*/round*/metrics.json` and writes
`replay_pprop.csv` beside this script. Both hit definitions are reported: `cumulative_hits` is
pProp >= 5 and `cumulative_enriched` is >= 3.5.

The geometry matters when reading this. Each round takes 10,000 of the ~220,000 still unpicked,
about 4.5%, and Figure 4.1 shows that at that depth a static kappa = 2 is worth nothing. So
round 1 is the control: any advantage there would be noise. What the refits do to rounds 2 and 3
is the actual question.

Usage: python replay_pprop_table.py
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in HERE.parents:
    if (_p / "chapter_common.py").exists():
        import sys
        sys.path.insert(0, str(_p))
from chapter_common import FT  # noqa: E402

REPLAY = FT / "outputs/kappa_replay_pprop"

rows = []
for path in sorted(REPLAY.glob("kappa*/seed*/round*/metrics.json")):
    m = json.loads(path.read_text())
    rows.append(dict(kappa=m["kappa"], seed=m["seed"], round=m["round"],
                     picked=m["cumulative_picked"], hits5=m["cumulative_hits"],
                     hits35=m["cumulative_enriched"], pool_hits=m["pool_hits_total"]))
d = pd.DataFrame(rows).sort_values(["kappa", "seed", "round"])
if len(d) != 12:
    raise SystemExit(f"expected 12 round records, found {len(d)}")
d.to_csv(HERE / "replay_pprop.csv", index=False)

pool_hits = int(d["pool_hits"].iloc[0])
print(f"pool holds {pool_hits:,} molecules at pProp >= 5\n")
print(d.to_string(index=False))

print("\nkappa = 2 minus kappa = 0, per seed and round:")
wide = d.set_index(["kappa", "seed", "round"])
for col, name in (("hits5", ">= 5  "), ("hits35", ">= 3.5")):
    for seed in (0, 1):
        deltas = [int(wide.loc[(2.0, seed, r), col] - wide.loc[(0.0, seed, r), col])
                  for r in (1, 2, 3)]
        print(f"  {name} seed {seed}: " + "  ".join(f"r{r} {v:+,}" for r, v in zip((1, 2, 3), deltas)))

held = d[d["round"] == 3].groupby("kappa")["hits5"].mean() / pool_hits
print("\nshare of the pool's >= 5 hits held after round 3: " +
      ", ".join(f"kappa {k:g} {100 * v:.1f}%" for k, v in held.items()))
print("wrote replay_pprop.csv")
