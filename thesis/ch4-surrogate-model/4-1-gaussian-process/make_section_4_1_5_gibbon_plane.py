#!/usr/bin/env python3
"""Section 3.4: log GIBBON over the (predicted mean, latent standard deviation) plane.

For q = 1, log GIBBON of a molecule is a deterministic function of its predicted mean and latent
variance (the noise variance is one constant per surrogate and the sampled maxima are shared by all
molecules of one surrogate). Each molecule's actual saved log GIBBON is therefore a value of one
surface per surrogate. Colour and contour lines (iso-score lines, interpolated between nearby
molecules and cut off where there are none) show that surface where molecules lie. Contours running
vertically mean the score follows the mean, running flat that it follows the latent standard
deviation.

Output
  fig3_4_3_gibbon_mean_std_plane.png

Run from the repo root:
  .venv/bin/python thesis/ch4-surrogate-model/4-1-gaussian-process/make_section_4_1_5_gibbon_plane.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from scipy.spatial import cKDTree
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
AMPC = REPO / "outputs" / "ampc"
OUT = HERE / "4-1-5-log-gibbon-distribution"
OUT.mkdir(parents=True, exist_ok=True)

# Same order as the rest of the chapter: ExactGP, ELBO, PLL.
SURR = [
    ("ExactGP", "exact_gp_sweep", "n20000_on_pinned"),
    ("ELBO", "variational_gp_sweep", "n20000_elbo_on_s10000"),
    ("PLL", "variational_gp_sweep", "n20000_pll_on_s10000"),
]
SETS = [("ampc_val_screen_232k_acq", "Validation"), ("gp_molformer_set", "Prior")]
N_PLOT = 20_000  # molecules drawn per panel
SEED = 0
ISOLATED = 0.05  # a point whose 5th neighbour is farther than this (mean, log10 std units) is isolated
MAX_EDGE = 0.10  # triangles with a longer edge (in mean, log10 std) span empty space and are dropped


def load(sweep: str, arm: str, name: str) -> pd.DataFrame:
    d = pd.read_csv(AMPC / sweep / arm / "eval" / f"{name}.csv",
                    usecols=["mean", "std_latent", "score_gibbon_log"]).dropna()
    return d


def main() -> None:
    rng = np.random.default_rng(SEED)
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.8}):
        fig, axes = plt.subplots(len(SETS), len(SURR), figsize=(6.5, 5.2), sharex=True, sharey=True,
                                 layout="constrained")
        for c, (sname, sweep, arm) in enumerate(SURR):
            frames = {nm: load(sweep, arm, nm) for nm, _ in SETS}
            # Colour is the percentile of log GIBBON among all molecules of this surrogate, both sets
            # pooled and unweighted, so equal colours mean equal standing in the ranking.
            pooled = np.sort(np.concatenate([f.score_gibbon_log.to_numpy() for f in frames.values()]))
            for f in frames.values():
                f["pct"] = 100.0 * np.searchsorted(pooled, f.score_gibbon_log.to_numpy(), side="right") / len(pooled)
            vmin, vmax = 0.0, 100.0
            for r, (nm, title) in enumerate(SETS):
                ax = axes[r, c]
                d = frames[nm]
                d = d.iloc[rng.choice(len(d), size=min(N_PLOT, len(d)), replace=False)]
                sc = ax.scatter(d["mean"], d["std_latent"], c=d.pct, s=2.5, vmin=vmin,
                                vmax=vmax, cmap="viridis", linewidths=0, rasterized=True)
                x, sd, v = d["mean"].to_numpy(), d["std_latent"].to_numpy(), d.pct.to_numpy()
                xy_all = np.column_stack([x, np.log10(sd)])
                kth = cKDTree(xy_all).query(xy_all, k=6)[0][:, -1]
                keep = kth < ISOLATED  # drop isolated points from the contour surface only
                x, sd, v, xy = x[keep], sd[keep], v[keep], xy_all[keep]
                tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
                t = tri.triangles
                edge = np.max([np.linalg.norm(xy[t[:, i]] - xy[t[:, (i + 1) % 3]], axis=1)
                               for i in range(3)], axis=0)
                tri.set_mask(edge > MAX_EDGE)
                ax.tricontour(mtri.Triangulation(x, sd, triangles=tri.triangles, mask=tri.mask), v,
                              levels=np.arange(10, 100, 10), colors="black", linewidths=0.6,
                              alpha=0.9, linestyles="solid")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.03, 0.05, 0.1]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(lambda t_, _: f"{t_:g}"))
                if r == 0:
                    ax.set_title(sname, fontsize=8.5)
                if c == 0:
                    ax.set_ylabel(f"{title}\nLatent standard deviation")
                if r == len(SETS) - 1:
                    ax.set_xlabel("Predicted mean")
            cb = fig.colorbar(sc, ax=axes[:, c], orientation="horizontal", location="bottom",
                              shrink=0.85, pad=0.04, aspect=25, label="Percentile of log GIBBON")
            cb.locator = FixedLocator([0, 50, 100])
            cb.update_ticks()
        out = OUT / "fig3_4_3_gibbon_mean_std_plane.png"
        fig.savefig(out, dpi=400)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
