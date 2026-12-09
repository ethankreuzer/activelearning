"""Figure 4.2.3: what the MC-dropout SD is worth, and where it stops being worth anything.

Both panels condition on the predicted mean, by splitting the 230,887-molecule Validation screen
into 50 equal-count groups of it; sigma correlates with the mean at rho ~ 0.80, so an
unconditional reading would mostly restate the prediction.

(a) Within each group, molecules are split into thirds by sigma and each third pooled across the
    50 groups: RMSE and mean sigma per band. Error rises with sigma, and sigma stays several
    times below the error, so it orders molecules but is not an error bar. Thirds rather than
    fifths, and named rather than numbered, so that this axis cannot be misread as panel (b)'s
    pProp axis, which spans the same digits.
(b) The Spearman correlation between sigma and |error| inside each group, against the group's
    mean prediction. It is near zero in the highest groups, which is the end acquisition draws
    from.

Chosen configuration (trunk 0.05, head 0.2), both seeds, T = 100 passes.

Drawn at the printed width in the chapter's house style (section 4.1): no in-figure title or
footnote, those live in the LaTeX caption, so the font sizes here are true sizes.

Usage: python plot_sigma_worth.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
for _p in Path(__file__).resolve().parents:  # chapter_common.py, make_chapter_figures.py
    for _c in (_p, _p / "ch4-surrogate-model", _p / "ch4-surrogate-model/4-2-mcdropout-minimol-ucb"):
        if (_c / "chapter_common.py").exists() or (_c / "make_chapter_figures.py").exists():
            sys.path.insert(0, str(_c))
from chapter_common import screen_predictions  # noqa: E402
import make_chapter_figures as old  # noqa: E402  (theme and label helper only)

plt = old.plt
C_ERR, C_SD, RULE = "#0072B2", "#E69F00", "#666666"
N_GROUPS, N_BANDS, SEEDS = 50, 3, ("seed0", "seed1")
BAND_LABELS = ("most\ncertain", "middle", "least\ncertain")


def quantile_groups(v, n):
    return np.digitize(v, np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]))


def per_seed(seed):
    truth, mu, sd = screen_predictions(seed)
    err = np.abs(truth - mu)
    big = err > np.quantile(err, 0.9)
    g = quantile_groups(mu, N_GROUPS)
    band = np.zeros(len(mu), dtype=int)
    rows = []
    for k in range(N_GROUPS):
        i = np.where(g == k)[0]
        band[i] = quantile_groups(sd[i], N_BANDS)
        rows.append((mu[i].mean(), spearmanr(sd[i], err[i])[0]))
    by_band = np.array([[np.sqrt(np.mean(err[band == j] ** 2)), sd[band == j].mean(),
                         100 * big[band == j].mean()] for j in range(N_BANDS)])
    return by_band, np.array(rows)


bands = np.stack([per_seed(s)[0] for s in SEEDS])         # [seed, band, (rmse, sd, big%)]
curves = np.stack([per_seed(s)[1] for s in SEEDS])        # [seed, group, (mean pred, rho)]
mean_band, mean_curve = bands.mean(0), curves.mean(0)
x = np.arange(N_BANDS)

with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8,
                     "grid.linewidth": 0.5}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")

    for off, j, colour, label in ((-0.2, 0, C_ERR, "Absolute error (RMSE)"),
                                  (0.2, 1, C_SD, "MC standard deviation")):
        # Bars are the two-seed mean. The seeds are not drawn: they differ by at most 0.005
        # (RMSE) and 0.001 (mean SD), which is far below the bar edge. The caption says so.
        a.bar(x + off, mean_band[:, j], 0.4, color=colour, label=label, zorder=2)
    a.set_ylim(0, 0.95)
    a.set_xticks(x, BAND_LABELS)
    old.lab(a, "SD band, at matched prediction", "Error and SD (pProp units)", "(a) What SD is worth")
    a.legend(frameon=False, loc="upper left")

    for s in range(len(SEEDS)):
        b.plot(curves[s, :, 0], curves[s, :, 1], ls="", marker="o", ms=2.4, color=C_ERR,
               alpha=0.40, zorder=2)
    b.plot(mean_curve[:, 0], mean_curve[:, 1], "-", color=C_ERR, lw=1.6, zorder=3)
    b.axhline(0, color=RULE, lw=0.8, zorder=1)
    b.axvline(3.5, color=RULE, lw=0.8, zorder=1)
    # Top-left of the rule: the only corner the curve leaves empty.
    b.text(3.5 - 0.10, 0.97, "pProp ≥ 3.5", transform=b.get_xaxis_transform(),
           rotation=90, ha="right", va="top", fontsize=8, color="#444444")
    old.lab(b, "Predicted pProp (group mean)", "Spearman, SD against |error|", "(b) Where it is worth it")

    fig.savefig(HERE / "sigma_worth.png", dpi=400)
plt.close(fig)
print("wrote sigma_worth.png")

print("max seed gap per band: " + ", ".join(
    f"{n} {np.abs(bands[0, :, j] - bands[1, :, j]).max():.4f}"
    for j, n in enumerate(("RMSE", "mean SD", "big-miss %"))))
for j, name in enumerate(("RMSE", "mean SD", "big-miss %")):
    print(f"{name} by band: " + ", ".join(f"{v:.3f}" for v in mean_band[:, j]))
above = mean_curve[mean_curve[:, 0] >= 3.5]
print(f"groups with mean prediction >= 3.5: {len(above)} of {N_GROUPS}, mean rho {above[:, 1].mean():.3f}")
top = mean_curve[mean_curve[:, 0] >= np.quantile(mean_curve[:, 0], 0.9)]
print(f"peak rho {mean_curve[:, 1].max():.3f} at predicted pProp "
      f"{mean_curve[np.argmax(mean_curve[:, 1]), 0]:.2f}; "
      f"highest group {mean_curve[-1, 1]:.3f} at {mean_curve[-1, 0]:.2f}; "
      f"top 10% of groups mean rho {top[:, 1].mean():.3f}")
