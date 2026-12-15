"""Print each GP surrogate's stratified band edges, as percentiles of its own pool.

``DiverseStratifiedSelector`` bands candidates by ``predicted_value()``, which for a GP is
the posterior mean of AmpC ``y``. The three surrogates are calibrated so differently (pool
median ``y`` 0.147 / 0.038 / 0.062 for ExactGP / ELBO / PLL) that one set of ``y`` edges
cannot serve all three, so each gets edges cut at percentiles of its OWN round-0 pool.

The pool used here is the K = 300, seed 42, RTB "."-blocked ladder arm, which is the same
sampler and surrogate the rerun's round 0 will use, so its ``gp_mean`` column is the right
stand-in for a round-0 pool that does not exist yet.

The edges printed are the LOWER edges of the three bands. Each band ends at the next edge
and the last at the diverse part's lowest pick; molecules below the first edge are never
sampled. Write them into each run's YAML and freeze them: recomputed edges would chase the
enrichment and later rounds would not be comparable to round 0.

Run: .venv/bin/python analyze_dock_selection/band_edges.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "thesis/ch5-single-fidelity-active-learning/5-1-beta-calibration-k-ladder/gp-arms-rtb"))
import arms  # noqa: E402

#: Percentiles of the pool's predicted y to cut the bands at.
CUTS = (50, 90, 99)

#: The diverse part takes 70% of the docks, so the stratified part draws this share.
STRATIFIED_FRACTION = 0.3

#: Docks per round, per surrogate, from GP_MULTI_ROUND_AL_RERUN.md.
DOCKS = {"exactgp": 5_000, "elbo": 20_000, "pll": 20_000}


def pool_predictions(surrogate: str, k: int = 300, seed: int = 42) -> pd.DataFrame:
    """Return the arm's predicted y and acquisition score over its generated pool."""
    path = arms.arm(surrogate, k, seed) / arms.SCORED
    if not path.exists():
        raise SystemExit(f"No scored samples for {surrogate} K={k} seed={seed}: {path}")
    pool = pd.read_csv(path, usecols=["gp_mean", "log_gibbon"])
    return pool[np.isfinite(pool.gp_mean) & np.isfinite(pool.log_gibbon)]


def diverse_cutoff(pool: pd.DataFrame, docks: int) -> float:
    """Lowest predicted y among the diverse picks, which caps every band from above.

    The selector bands only what sits BELOW the diverse part's lowest pick. Diverse greedy
    walks the GIBBON ranking, so this takes the top ``0.7 * docks`` by score as a stand-in;
    the real walk skips near-copies and so reaches even deeper, making this an upper bound
    on the cutoff.
    """
    return pool.nlargest(round(docks * (1 - STRATIFIED_FRACTION)), "log_gibbon").gp_mean.min()


def main() -> None:
    for surrogate in ("exactgp", "elbo", "pll"):
        print()
        pool = pool_predictions(surrogate)
        y = pool.gp_mean.to_numpy(dtype=float)
        edges = np.percentile(y, CUTS)
        print(f"{surrogate}  (pool {len(y):,}; median {np.median(y):.3f}, max {y.max():.3f})")
        cutoff = diverse_cutoff(pool, DOCKS[surrogate])
        live = [f"p{c}" for c, e in zip(CUTS, edges) if e < cutoff]
        print(
            f"  diverse part's cutoff {cutoff:.4f} (pool percentile "
            f"{(y < cutoff).mean() * 100:.1f}); bands surviving it: "
            f"{', '.join(live) if live else 'NONE -- the stratified docks all become fill'}"
        )
        print(f"  band_edges: [{', '.join(f'{e:.3f}' for e in edges)}]   # p{', p'.join(map(str, CUTS))}")
        # What each band holds, if the diverse part's cutoff does not cut the top one short.
        per_band = round(DOCKS[surrogate] * STRATIFIED_FRACTION / len(CUTS))
        for low, high in zip(edges, (*edges[1:], np.inf)):
            members = int(((y >= low) & (y < high)).sum())
            label = f"{low:.3f} to {'inf' if np.isinf(high) else f'{high:.3f}'}"
            short = "  <-- fewer molecules than draws" if members < per_band else ""
            print(f"    band {label}: {members:,} molecules, {per_band:,} drawn{short}")
        below = int((y < edges[0]).sum())
        print(f"    below the first edge, never sampled: {below:,} molecules")


if __name__ == "__main__":
    main()
