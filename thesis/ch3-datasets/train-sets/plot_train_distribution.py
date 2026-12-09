"""Figure 3.2.1: the training set's pProp distribution against the library it was drawn from.

ampc_svgpscale_300000 (300,000 molecules) against a uniform 10M sample of the 1.7B AmpC library,
each bin as a share of its own set, so the two sizes are comparable and the vertical gap is the
over-representation factor. The library histogram is read once from the
gzipped library and cached beside this script.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_train_distribution.py [--recount]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists() or (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import AL, FT  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
C_TRAIN, C_LIB, RULE = "#0072B2", "#999999", "#666666"
BINS = np.linspace(0.0, 8.0, 81)
LIBRARY = AL / "data/ampc_unif_random_10M.csv.gz"
CACHE = HERE / "library_pprop_hist.npz"


def library_counts(recount: bool) -> tuple[np.ndarray, int]:
    """Histogram of the 10M uniform library sample on BINS, cached (the read takes minutes)."""
    if CACHE.exists() and not recount:
        z = np.load(CACHE)
        if np.array_equal(z["bins"], BINS):
            return z["counts"], int(z["n"])
    counts, n = np.zeros(len(BINS) - 1), 0
    for chunk in pd.read_csv(LIBRARY, usecols=["pprop_1p7b"], chunksize=1_000_000):
        v = chunk["pprop_1p7b"].to_numpy()
        counts += np.histogram(v, bins=BINS)[0]
        n += len(v)
    np.savez(CACHE, counts=counts, n=n, bins=BINS)
    print(f"cached {n:,} library molecules in {CACHE.name}")
    return counts, n


def share(counts: np.ndarray, n: int) -> np.ndarray:
    """Each bin's share of its own set, so the two sizes are comparable and the gap reads as enrichment."""
    return counts / n


train = pd.read_csv(FT / "data/surrogate_v1/pprop/ampc_svgpscale_300000.csv")["pprop"].to_numpy()
assert len(train) == 300_000
lib_counts, lib_n = library_counts("--recount" in sys.argv)
train_counts = np.histogram(train, bins=BINS)[0]
centers = 0.5 * (BINS[:-1] + BINS[1:])

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 9, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    ax.fill_between(centers, share(lib_counts, lib_n), step="mid", color=C_LIB, alpha=0.55,
                    lw=0.0, label=f"Library ({lib_n / 1e6:.0f}M uniform sample)")
    ax.step(centers, share(train_counts, len(train)), where="mid", color=C_TRAIN, lw=1.4,
            label="Training set (300k)")
    ax.axvline(3.5, color=RULE, ls="-", lw=0.8)
    ax.text(3.5 + 0.06, 0.03, "pProp ≥ 3.5", transform=ax.get_xaxis_transform(), rotation=90,
            ha="left", va="bottom", fontsize=8, color="#444444")
    ax.set_yscale("log")
    ax.set_xlim(0, 6.0)
    old.lab(ax, "pProp", "Share of the set")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(HERE / "train_distribution.png", dpi=400)
plt.close(fig)
print("wrote train_distribution.png")

for lo in (3.5, 4.0, 5.0):
    t, l = (train >= lo).mean(), lib_counts[centers >= lo].sum() / lib_n
    print(f"pProp >= {lo}: training {t * 100:.3f}%  library {l * 100:.4f}%  enrichment {t / l:.1f}x")
