"""Table 7.1b: does kappa change which validation-screen molecules the reward ranks highest?

Score every molecule of the 230,887-molecule screen with the pProp-scale UCB reward,
`g(min(mean + kappa * SD, peak of g))`, ties broken at random, and compare the top N with the kappa = 0 top N. Writes
`kappa_ranking_pprop.csv` beside this script.

Usage: python kappa_ranking_pprop.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    if (_p / "chapter_common.py").exists() or (_p / "make_chapter_figures.py").exists():
        sys.path.insert(0, str(_p))
from chapter_common import hit_rate_table, screen_predictions, top_weights  # noqa: E402

KAPPAS = [0, 1, 2, 3, 4, 5, 10, 20, 50]  # 4 included: the screen optimum of Figure 4.1
grid, table = hit_rate_table()
peak = grid[np.argmax(table)]


rows = []
for seed in ["seed0", "seed1"]:
    truth, mean, sd = screen_predictions(seed)
    for n in [10_000, 25_000]:
        base = top_weights(np.interp(np.minimum(mean, peak), grid, table), n)
        for k in KAPPAS:
            ucb = mean + k * sd
            w = top_weights(np.interp(np.minimum(ucb, peak), grid, table), n)
            rows.append(dict(seed=seed, n=n, kappa=k,
                             overlap=(base * w).sum() / n,
                             mean_sd=(sd * w).sum() / n,
                             hits5=(w * (truth >= 5)).sum(),
                             hits35=(w * (truth >= 3.5)).sum(),
                             above_peak=int((ucb > peak).sum())))
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "kappa_ranking_pprop.csv", index=False)
print(f"g peaks at pProp {peak:.3f}")
print(out.to_string(index=False))
print(out.groupby(["n", "kappa"])[["overlap", "mean_sd", "hits5", "hits35", "above_peak"]].mean().to_string())
