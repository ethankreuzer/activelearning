"""Does the MC spread collapse where labels arrive?

That is the mechanism the whole kappa argument rests on. If sigma does not fall
on the molecules whose labels the surrogate has just been refit on, then kappa
cannot help in principle, whatever the acquisition does.

Measured on the 2026-12-01 three-round kappa replay
(`finetune_minimol/outputs/kappa_replay/`), which refit the surrogate from
scratch each round on the 300k training set plus every pick so far, and saved
all T = 100 screen passes per round. So:

    round r picks -> refit -> round r+1 passes

and sigma on the picked rows can be compared before and after the refit that
included them.

Two controls, because the raw before/after ratio is not enough:

1. `ratio_rest` -- the same ratio on rows never picked, which absorbs any
   global drift in sigma from retraining on 3% more data.
2. `ratio_rest_matched` -- the same, restricted to unpicked molecules with the
   same round-r predicted mean as the picks, in 50 quantile bins of that mean,
   averaged over bins weighted by the number of picks in each. This matters
   because the picks are the high-mean tail and sigma rises with the mean
   (picked sigma 0.227 against 0.168 overall at kappa 0), so without it the
   comparison confounds "labels arrived" with "high prediction".

Writes sigma_collapse.csv beside itself and prints what it writes.

    python sigma_collapse.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

REPLAY = Path("/home/mila/k/kreuzere/finetune_minimol/outputs/kappa_replay")
OUT = Path(__file__).resolve().parent
N_BINS = 50


def matched_ratio(sd_before, sd_after, mean_before, picked, seen):
    """Mean sd_after/sd_before over never-picked rows, matched to `picked` on mean_before.

    Bins mean_before into N_BINS quantile bins over all rows, takes the
    never-picked ratio within each bin, and averages the bins weighted by how
    many of `picked` fall in each -- i.e. the counterfactual collapse for a set
    with the picks' own distribution of predicted mean, had its labels not
    arrived. `seen` (every row in the refit's training set) is excluded from the
    control, while `picked` (this round's picks only) sets the weights.
    """
    edges = np.quantile(mean_before, np.linspace(0, 1, N_BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    which = np.digitize(mean_before, edges[1:-1])
    num = den = 0.0
    for b in range(N_BINS):
        in_bin = which == b
        pick_n = int((in_bin & picked).sum())
        rest = in_bin & ~seen
        if pick_n == 0 or rest.sum() < 50:
            continue
        num += pick_n * (sd_after[rest].mean() / sd_before[rest].mean())
        den += pick_n
    return num / den if den else np.nan


rows = []
for kappa in (0, 5, 10, 20, 50):
    for seed in (0, 1):
        arm = REPLAY / f"kappa{kappa}" / f"seed{seed}"
        if not arm.exists():
            continue
        for r in (1, 2):
            f_after = arm / f"round{r + 1}/screen_samples.npy"
            if not f_after.exists():
                continue
            before = np.load(arm / f"round{r}/screen_samples.npy")
            after = np.load(f_after)
            sd_b, sd_a = before.std(0, ddof=1), after.std(0, ddof=1)
            mean_b = before.mean(0)

            picked = np.zeros(before.shape[1], bool)
            picked[pd.read_csv(arm / f"round{r}/picks.csv").row.values] = True
            # every row in the training set of the refit, so "never picked" is clean
            seen = np.zeros_like(picked)
            for rr in range(1, r + 1):
                seen[pd.read_csv(arm / f"round{rr}/picks.csv").row.values] = True

            ratio_picked = sd_a[picked].mean() / sd_b[picked].mean()
            ratio_rest = sd_a[~seen].mean() / sd_b[~seen].mean()
            ratio_matched = matched_ratio(sd_b, sd_a, mean_b, picked, seen)
            rows.append(dict(
                kappa=kappa, seed=seed, refit=f"r{r}->r{r+1}",
                sd_picked_before=sd_b[picked].mean(),
                sd_picked_after=sd_a[picked].mean(),
                sd_rest_before=sd_b[~seen].mean(),
                ratio_picked=ratio_picked,
                ratio_rest=ratio_rest,
                ratio_rest_matched=ratio_matched,
                excess=ratio_picked / ratio_rest,
                excess_matched=ratio_picked / ratio_matched,
            ))

res = pd.DataFrame(rows)
res.to_csv(OUT / "sigma_collapse.csv", index=False)
pd.set_option("display.width", 250)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nexcess[_matched] < 1: sigma fell MORE on the just-labelled molecules than on"
      "\ncomparable molecules whose labels did not arrive. Written to"
      f"\n{OUT / 'sigma_collapse.csv'}")
