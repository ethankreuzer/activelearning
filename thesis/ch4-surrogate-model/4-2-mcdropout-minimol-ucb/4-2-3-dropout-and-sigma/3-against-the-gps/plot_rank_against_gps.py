"""Figure 4.2.4: the GP within-bin rank panel with the MC-dropout network added.

Reproduces the panel of section 4.1.4 and overlays the MiniMol MC-dropout surrogate, so all four
surrogates' uncertainty can be compared on one axis -- the only place in the thesis that asks
whether the network's uncertainty is better than the Gaussian processes'.

Everything is on the y scale, which is the GPs' native one. The network predicts pProp, so each
of its 100 dropout passes is mapped through g and the mean and SD are taken on y -- the same two
moments the GPs report, not g applied to a pProp mean.

Caveats: the GPs carry latent SD (noise excluded) and the network the dropout spread; the GPs
were fitted on 20,000 molecules and the network on 300,000; the network is shown per seed.

Drawn at the printed width in the chapter's house style (section 4.1).

Usage: .venv/bin/python thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb/
       4-2-3-dropout-and-sigma/against-the-gps/plot_rank_against_gps.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AL = Path("/home/mila/k/kreuzere/activelearning")
FT = Path("/home/mila/k/kreuzere/finetune_minimol")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(AL / "thesis/ch4-surrogate-model"))
sys.path.insert(0, str(AL / "thesis/ch4-surrogate-model/4-2-mcdropout-minimol-ucb"))
import make_chapter_figures as old  # noqa: E402
from chapter_common import hit_rate_table  # noqa: E402

plt = old.plt
GP = {"exact": ("ExactGP", "exact_gp_sweep", "n20000_on_pinned"),
      "pll": ("PLL", "variational_gp_sweep", "n20000_pll_on_s10000"),
      "elbo": ("ELBO", "variational_gp_sweep", "n20000_elbo_on_s10000")}
NET_COL = "#CC79A7"
EDGES = old.YBIN_EDGES
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
NET = FT / "outputs/surrogate_pprop_v1/stage2_v1/e7b59f31"
MIN_N = 50


def within_bin(mean, sd, err):
    idx = np.clip(np.digitize(mean, EDGES) - 1, 0, len(CENTRES) - 1)
    return np.array([spearmanr(sd[idx == b], err[idx == b])[0] if (idx == b).sum() >= MIN_N else np.nan
                     for b in range(len(CENTRES))]), np.bincount(idx, minlength=len(CENTRES))


grid, table = hit_rate_table()          # g, on a pProp grid
screen = pd.read_csv(FT / "data/surrogate_v1/ampc_val_screen_232k_labelled.csv")
y_true = screen["y"].to_numpy(float)

with plt.rc_context({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
    fig, ax = plt.subplots(figsize=(6.5, 3.1), layout="constrained")

    for k, (label, sweep, arm) in GP.items():
        d = pd.read_csv(AL / f"outputs/ampc/{sweep}/{arm}/eval/ampc_val_screen_232k.csv",
                        usecols=["y", "mean", "std_latent"]).dropna()
        rho, n = within_bin(d["mean"].to_numpy(), d.std_latent.to_numpy(),
                            (d["mean"] - d.y).abs().to_numpy())
        ok = ~np.isnan(rho)
        ax.plot(CENTRES[ok], rho[ok], color=old.FAM_COL[k], lw=1.4, marker="o", ms=4, zorder=3,
                label=label)
        print(f"{label:8s} n={len(d):,}  " + " ".join(f"{v:+.2f}" if np.isfinite(v) else "  --"
                                                      for v in rho))

    for s, (seed, style) in enumerate((("seed0", "-"), ("seed1", "--"))):
        passes = np.load(NET / seed / "samples_screen.npy").astype(np.float64)   # [T, N] pProp
        y_pass = np.interp(passes, grid, table)                                  # each pass -> y
        mu, sd = y_pass.mean(0), y_pass.std(0)
        if len(mu) != len(y_true):
            raise SystemExit(f"{seed}: {len(mu)} passes against {len(y_true)} screen rows")
        rho, n = within_bin(mu, sd, np.abs(mu - y_true))
        ok = ~np.isnan(rho)
        ax.plot(CENTRES[ok], rho[ok], color=NET_COL, lw=1.4, ls=style, marker="o", ms=4, zorder=4,
                label=f"MC-dropout net ({seed[-1]})")
        print(f"net {seed}  T={passes.shape[0]}  " + " ".join(f"{v:+.2f}" if np.isfinite(v) else "  --"
                                                              for v in rho))
        print(f"          molecules per bin: {n[:len(CENTRES)]}")

    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_ylim(-1, 1)
    old.lab(ax, "Predicted mean y (bin centre)", "Spearman: SD vs. |error|")
    fig.legend(loc="outside lower center", ncol=5, frameon=False, fontsize=7.5)
    fig.savefig(HERE / "rank_against_gps.png", dpi=400)
plt.close(fig)
print(f"wrote {HERE / 'rank_against_gps.png'}")
