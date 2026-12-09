"""Does labelling a molecule shrink its MC spread? Cross-arm difference-in-differences.

The within-arm version of this question is not identified: a pick is a deterministic function of
`mean + kappa*sigma`, so no control group shares the picks' (mean, sigma) while differing in
whether its labels arrived, and matching on the mean alone selects the treated group on sigma --
where re-estimation shrinks a sigma chosen for being large.

Round 1 of the replay fixes that. Every kappa arm scores round 1 with the SAME surrogate and then
picks a different 10,000 molecules, so for a molecule picked by arm A and not by arm B:

  * its spread before the refit is an estimate of one and the same quantity (same checkpoint),
  * its labels enter arm A's refit and not arm B's.

Comparing that molecule's post-refit spread ACROSS the two arms therefore varies the labels while
holding the molecule fixed. The two refits also differ globally -- they trained on different
10,000 molecules -- so the estimate is a difference-in-differences against a placebo set.

  treated   only_A = picked by A, not by B      labels in A only
  placebo   both   = picked by both             labels in both, so zero differential treatment,
                                                and matched in prediction region (unlike the
                                                never-picked bulk, which sits far lower)

  r(i)   = log( sigma_after_A(i) / sigma_after_B(i) )
  DiD_A  = mean r(only_A) - mean r(both)        expected NEGATIVE: labels shrink sigma in A
  DiD_B  = mean r(only_B) - mean r(both)        expected POSITIVE, and about -DiD_A

DiD_A and DiD_B are estimated from disjoint molecule sets and must come out opposite in sign and
close in size. That symmetry is the check that this is measuring labels and not an arm artifact.

    python cross_arm_did.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

REPLAY = Path("/home/mila/k/kreuzere/finetune_minimol/outputs/kappa_replay")
OUT = Path(__file__).resolve().parent
PAIRS = [(0, 10), (0, 20), (0, 50), (5, 50)]
SEEDS = (0, 1)


def arm_round1_picks(kappa: int, seed: int) -> np.ndarray:
    return pd.read_csv(REPLAY / f"kappa{kappa}/seed{seed}/round1/picks.csv").row.values


def sigma(kappa: int, seed: int, rnd: int) -> np.ndarray:
    return np.load(REPLAY / f"kappa{kappa}/seed{seed}/round{rnd}/screen_samples.npy").std(0, ddof=1)


def summarise(values: np.ndarray) -> tuple[float, float]:
    """Mean and its standard error."""
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


rows = []
for ka, kb in PAIRS:
    for seed in SEEDS:
        pa, pb = arm_round1_picks(ka, seed), arm_round1_picks(kb, seed)
        only_a = np.setdiff1d(pa, pb, assume_unique=True)
        only_b = np.setdiff1d(pb, pa, assume_unique=True)
        both = np.intersect1d(pa, pb, assume_unique=True)
        if len(both) < 200 or min(len(only_a), len(only_b)) < 200:
            continue

        # Same molecule, two refits: one saw its label, the other did not.
        r = np.log(sigma(ka, seed, 2) / sigma(kb, seed, 2))
        # Sanity: before the refit both arms used one checkpoint, so the pre-refit spreads of the
        # treated sets should already agree up to MC noise. Reported, not corrected for.
        sb_a, sb_b = sigma(ka, seed, 1), sigma(kb, seed, 1)

        m_both, se_both = summarise(r[both])
        m_a, se_a = summarise(r[only_a])
        m_b, se_b = summarise(r[only_b])
        did_a, did_b = m_a - m_both, m_b - m_both
        rows.append(dict(
            arm_A=ka, arm_B=kb, seed=seed,
            n_only_A=len(only_a), n_only_B=len(only_b), n_both=len(both),
            pre_sigma_ratio_onlyA=float(sb_a[only_a].mean() / sb_b[only_a].mean()),
            logr_both=m_both, se_both=se_both,
            logr_only_A=m_a, logr_only_B=m_b,
            did_A=did_a, did_B=did_b,
            did_A_pct=100 * (np.exp(did_a) - 1), did_B_pct=100 * (np.exp(did_b) - 1),
            se_did_A=float(np.hypot(se_a, se_both)), se_did_B=float(np.hypot(se_b, se_both)),
        ))

res = pd.DataFrame(rows)
res.to_csv(OUT / "cross_arm_did.csv", index=False)
pd.set_option("display.width", 250)
cols = ["arm_A", "arm_B", "seed", "n_only_A", "n_both", "pre_sigma_ratio_onlyA",
        "did_A_pct", "se_did_A", "did_B_pct", "se_did_B"]
print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print("\ndid_A_pct: %% change in sigma from a molecule's label entering arm A's refit instead of"
      "\narm B's, against molecules both arms labelled. Negative = labels shrink the spread."
      "\ndid_B_pct is the mirror on a disjoint set and should be opposite in sign."
      "\npre_sigma_ratio_onlyA near 1.0 confirms the two arms' round-1 spreads agree before"
      f"\nany refit.\n\nwrote {OUT / 'cross_arm_did.csv'}")
