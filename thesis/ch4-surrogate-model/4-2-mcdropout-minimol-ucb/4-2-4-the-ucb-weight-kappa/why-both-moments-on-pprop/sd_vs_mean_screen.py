"""Table 5.2 repeated on the 230,887-molecule labelled screen, from its saved T = 100 passes.

Same passes mapped to both scales. Writes `sd_vs_mean_screen.csv` beside this script.

Usage: python sd_vs_mean_screen.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    if (_p / "chapter_common.py").exists() or (_p / "make_chapter_figures.py").exists():
        sys.path.insert(0, str(_p))
from chapter_common import GRID, hit_rate_table, screen_predictions  # noqa: E402

grid, table = hit_rate_table()
rows = []
for seed in ["seed0", "seed1"]:
    passes = np.load(GRID / seed / "samples_screen.npy").astype(np.float64)
    truth, mean, _ = screen_predictions(seed)
    if passes.shape[0] != 100:
        passes = passes.T
    # the saved passes must be the pProp passes behind predictions_screen.csv
    assert np.abs(passes.mean(0) - mean).max() < 1e-3
    y = np.interp(passes, grid, table)
    for name, a in [("y", y), ("pProp", passes)]:
        m, s = a.mean(0), a.std(0)
        for subset, keep in [("all", truth >= -np.inf), ("true pProp >= 3.5", truth >= 3.5)]:
            keep = keep & (m > 0) & (s > 0)
            lm, ls = np.log(m[keep]), np.log(s[keep])
            rows.append(dict(seed=seed, scale=name, subset=subset, n=int(keep.sum()),
                             corr=np.corrcoef(m[keep], s[keep])[0, 1],
                             r2_log=np.corrcoef(lm, ls)[0, 1] ** 2,
                             slope=np.polyfit(lm, ls, 1)[0],
                             sd_over_mean_median=np.median(s[keep] / m[keep])))
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "sd_vs_mean_screen.csv", index=False)
print(out.to_string(index=False))
