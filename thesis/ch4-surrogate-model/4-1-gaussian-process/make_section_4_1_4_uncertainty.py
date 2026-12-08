#!/usr/bin/env python3
"""Section 3.3 (restructured): predictive uncertainty for the three chosen surrogates.

Surrogates: ExactGP (prior on), PLL (prior on, 10k steps), ELBO (prior on, 10k steps); n=20,000.
Sets: Validation and GP-Molformer ("the prior"). Writes only into restructured/4-1-4-variance-and-uncertainty/.

Outputs
  fig3_3_1_uncertainty_allocation.png   noise variance vs median latent variance, one panel per set
  fig3_3_2_calibration_curve.png        empirical vs nominal coverage of the total-variance intervals
  table3_3_1_nlpd_crps.csv / .md        NLPD and CRPS, Validation and Prior (GP-Molformer)
  fig3_3_3_within_bin_rank.png          Spearman of latent SD vs |error| within bins of the PREDICTED score

Run from the repo root:
  .venv/bin/python thesis/ch4-surrogate-model/4-1-gaussian-process/make_section_4_1_4_uncertainty.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_chapter_figures as old  # noqa: E402  (constants and theme only)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpmol_labels  # noqa: E402

plt = old.plt
AMPC = old.AMPC
OUT = HERE / "4-1-4-variance-and-uncertainty"
OUT.mkdir(parents=True, exist_ok=True)

SURR = {  # key: (label, arm, sweep dir, results csv)
    "exact": ("ExactGP", "n20000_on_pinned", "exact_gp_sweep", "exact_gp_sweep_results.csv"),
    "pll": ("PLL, 10k steps", "n20000_pll_on_s10000", "variational_gp_sweep", "variational_gp_sweep_results.csv"),
    "elbo": ("ELBO, 10k steps", "n20000_elbo_on_s10000", "variational_gp_sweep", "variational_gp_sweep_results.csv"),
}
SETS = [("val", "Validation"), ("gpmol", "Prior (GP-Molformer)")]
COL = old.FAM_COL  # ExactGP blue, PLL green, ELBO orange, shared by every figure


def load(key, ds, cols):
    """Eval frame for one surrogate and set. GP-Molformer's y is replaced by the corrected label (see gpmol_labels.py)."""
    _, arm, sweep, _ = SURR[key]
    cols = list(cols)
    need = cols + (["SMILES"] if ds == "gpmol" and "SMILES" not in cols else [])
    d = pd.read_csv(AMPC / sweep / arm / "eval" / f"{old.DS_FILE[ds]}.csv", usecols=need).dropna()
    if ds == "gpmol" and "y" in cols:
        d = gpmol_labels.with_new_y(d).drop(columns=[] if "SMILES" in cols else ["SMILES"])
    return d


def noise_var(key):
    _, arm, _, csv = SURR[key]
    r = pd.read_csv(AMPC / csv).query("arm == @arm")
    assert len(r) == 1, (key, len(r))
    return float(r.learned_noise_std_original.iloc[0]) ** 2


def legend_handles(kind="line"):
    mk = dict(marker="o", ls="" if kind == "dot" else "-", ms=11 if kind == "dot" else 6, lw=2.4)
    return [Line2D([], [], color=COL[k], label=SURR[k][0], **mk) for k in SURR]


def finish(fig, name, title, note, handles):
    w, h = fig.get_size_inches()
    note_lines = len(note) // 160 + 1
    bottom = (0.35 + 0.42 + 0.2 * note_lines) / h
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=13,
               bbox_to_anchor=(0.5, 0.2 * note_lines / h + 0.02))
    fig.text(0.01, 0.08 / h, note, fontsize=10.5, color="#444444", va="bottom", ha="left", wrap=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ 3.3.1 allocation
def fig_allocation(sets=("val", "gpmol")):
    """One figure per held-out set; left = whole set, right = enriched + hits (block != 0)."""
    from scipy.stats import gaussian_kde
    rng = np.random.default_rng(0)
    lat, med, cnt = {}, {}, {}
    for k in SURR:
        for ds, _ in SETS:
            d = load(k, ds, ["std_latent", "block"])
            for sub, m in (("whole", np.ones(len(d), bool)), ("enr_hit", (d.block != 0).to_numpy())):
                v = d.std_latent.to_numpy()[m] ** 2
                lat[(k, ds, sub)], med[(k, ds, sub)], cnt[(ds, sub)] = v, float(np.median(v)), int(m.sum())
    noise = {k: noise_var(k) for k in SURR}
    lo = min(min(noise.values()), min(v.min() for v in lat.values())) / 3
    hi = max(max(noise.values()), max(v.max() for v in lat.values())) * 3
    half = 0.2  # maximum violin half-width in decades of the (log) x-axis
    panels = [("whole", "Whole set"), ("enr_hit", "pProp ≥ 3.5")]
    for ds, _ in [x for x in SETS if x[0] in sets]:
        use = panels if ds == "val" else panels[:1]  # GP-Molformer has no usable enriched + hits (8 molecules after relabelling)
        # drawn at the printed width; title and explanation live in the LaTeX caption
        with plt.rc_context({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                             "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
            fig, axes = plt.subplots(1, len(use), figsize=(6.5, 3.45), sharey=True,
                                     squeeze=False, layout="constrained")
            for ax, (sub, sname) in zip(axes[0], use):
                for k in SURR:
                    lv = np.log10(lat[(k, ds, sub)])
                    kde = gaussian_kde(rng.choice(lv, size=min(len(lv), 30000), replace=False))
                    grid = np.linspace(lv.min(), lv.max(), 300)
                    w = half * kde(grid) / kde(grid).max()
                    xc = np.log10(noise[k])
                    ax.fill_betweenx(10 ** grid, 10 ** (xc - w), 10 ** (xc + w), color=COL[k], alpha=0.75, lw=0.6,
                                     edgecolor="black", zorder=3)
                    m = med[(k, ds, sub)]
                    ax.scatter(noise[k], m, s=18, color="white", edgecolor="black", linewidths=0.9, zorder=4)
                    exp = int(np.floor(np.log10(m)))
                    ax.annotate(f"${m / 10 ** exp:.1f}\\times10^{{{exp}}}$", (10 ** (xc + half), m),
                                textcoords="offset points", xytext=(2, -2.5), fontsize=6.5, color="#222222")
                ax.plot([lo, hi], [lo, hi], color="#888888", ls="--", lw=0.9, zorder=1)
                # label sits just under the diagonal, parallel to it
                ax.text(5e-5, 2.2e-5, "noise = latent", rotation=45, rotation_mode="anchor", ha="center", va="center",
                        fontsize=6.5, color="#555555")
                ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_aspect("equal", adjustable="box")
                where = "Validation" if ds == "val" else "Prior"
                title = f"Whole {where} set" if sub == "whole" else f"{where}, {sname}"
                ax.set_title(f"{title} (n = {cnt[(ds, sub)]:,})")
                ax.set_xlabel("Noise variance")
            axes[0][0].set_ylabel("Latent variance of f(x)")
            handles = [Line2D([], [], color=COL[k], marker="o", ls="", ms=6, label=SURR[k][0].split(",")[0]) for k in SURR]
            fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
            tag = {"val": "a_validation", "gpmol": "b_gpmolformer"}[ds]
            fig.savefig(OUT / f"fig3_3_1{tag}_uncertainty_allocation.png", dpi=400)
        plt.close(fig)
        print("wrote", f"fig3_3_1{tag}_uncertainty_allocation.png")
    return med, noise


# ------------------------------------------------------------------ 3.3.2 calibration curve
def fig_calibration():
    nominal = np.linspace(0.0, 1.0, 101)
    zq = norm.ppf(0.5 + nominal / 2)  # central interval half-width in SDs
    cov90 = {}
    panels = [("val", False, "Validation set"), ("val", True, "Validation, pProp ≥ 3.5"), ("gpmol", False, "Prior set")]
    # drawn at the printed width; title and explanation live in the LaTeX caption
    with plt.rc_context({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
        fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.65), sharey=True, layout="constrained")
        for ax, (ds, top_only, title) in zip(axes, panels):
            ax.plot([0, 1], [0, 1], color="#444444", ls="--", lw=0.9, zorder=1)
            for k in SURR:
                d = load(k, ds, ["y", "mean", "std_total", "block"])
                if top_only:
                    d = d[d.block != 0]  # enriched + hits
                absz = np.abs((d.y - d["mean"]).to_numpy() / d.std_total.to_numpy())
                emp = np.array([(absz <= q).mean() for q in zq])
                ax.plot(nominal, emp, color=COL[k], lw=1.6, zorder=3)
                cov90[(k, title)] = float(emp[90])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_box_aspect(1)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.set_title(title, fontsize=8.5)
            ax.set_xlabel("Nominal coverage")
        axes[0].set_ylabel("Empirical coverage")
        handles = [Line2D([], [], color=COL[k], lw=1.6, label=SURR[k][0].split(",")[0]) for k in SURR]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
        fig.savefig(OUT / "fig3_3_2_calibration_curve.png", dpi=400)
    plt.close(fig)
    print("wrote fig3_3_2_calibration_curve.png")
    return cov90


# ------------------------------------------------------------------ Table 3.3.1
def table_nlpd_crps():
    rows = []
    for k, (name, arm, _, csv) in SURR.items():
        r = pd.read_csv(AMPC / csv).query("arm == @arm").iloc[0]
        rec = {"Surrogate": name}
        for ds, dname in SETS:
            d = load(k, ds, ["y", "mean", "std_total"])
            z = (d.y - d["mean"]).to_numpy() / d.std_total.to_numpy()
            sd = d.std_total.to_numpy()
            nlpd = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2))
            crps = float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
            # must agree with the sweep CSV that the old figures used
            if ds == "val":  # the sweep CSV's gpmol columns used the stale labels, so only Validation can be cross-checked
                assert abs(nlpd - r[f"{ds}_nlpd"]) < 5e-3 and abs(crps - r[f"{ds}_crps"]) < 5e-4, (name, ds, nlpd, r[f"{ds}_nlpd"])
            rec[f"{dname} NLPD"] = round(nlpd, 3)
            rec[f"{dname} CRPS"] = round(crps, 4)
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table3_3_1_nlpd_crps.csv", index=False)
    cols = list(t.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (OUT / "table3_3_1_nlpd_crps.md").write_text("\n".join(md) + "\n")
    return t


# ------------------------------------------------------------------ 3.3.3 within-bin ranking
# Bins are on the PREDICTED score, not the true one: latent SD is strongly correlated with the
# mean, so conditioning on the true y leaves |error| ~ |mean - y_bin| a function of the mean and
# the SD-mean coupling reappears as a spurious SD-|error| correlation. Conditioning on the
# prediction holds that confounder fixed.
def fig_within_bin():
    edges = old.YBIN_EDGES
    centers = 0.5 * (edges[:-1] + edges[1:])
    nb = len(centers)
    fig, ax0 = plt.subplots(1, 1, figsize=(8.2, 6.2))
    axes = [ax0]
    for ax, (ds, dname) in zip(axes, SETS[:1]):  # Validation only: after relabelling GP-Molformer has essentially one populated 0.06 bin
        last_edge = 0.0
        for k in SURR:
            d = load(k, ds, ["y", "mean", "std_latent"])
            err = (d["mean"] - d.y).abs().to_numpy()
            lat = d.std_latent.to_numpy()
            idx = np.clip(np.digitize(d["mean"].to_numpy(), edges) - 1, 0, nb - 1)
            rho = np.array([spearmanr(lat[idx == b], err[idx == b])[0] if (idx == b).sum() >= 50 else np.nan
                            for b in range(nb)])
            ok = ~np.isnan(rho)
            last_edge = max(last_edge, float(edges[np.where(ok)[0].max() + 1]))
            ax.plot(centers[ok], rho[ok], color=COL[k], lw=2.8, marker="o", ms=7, zorder=3)
        for x in (0.262, 0.525):
            ax.axvline(x, color="#888888", ls=":", lw=1.6)
        ax.axhline(0, color="#444444", lw=1)
        ax.set_ylim(-1, 1)
        if ds == "gpmol":  # crop to the right edge of the last plotted bin
            ax.set_xlim(0, last_edge)
        old.lab(ax, "Predicted score (bin centre; bins of 0.06)",
                "Spearman: latent SD vs |error| within the bin\n(positive = more uncertain where more wrong)", dname)
    finish(fig, "fig3_3_3_within_bin_rank.png",
           "Figure 3.3.3 — Among molecules the model scores alike, does latent uncertainty rank the errors?",
           "20k training molecules, lengthscale prior on; PLL and ELBO at 10,000 steps. Each point is the Spearman correlation between a "
           "molecule's latent standard deviation and its absolute prediction error within one bin of the PREDICTED score (width 0.06; "
           "bins under 50 molecules dropped). Binning on the prediction, not on the true score, is what removes the part of the "
           "SD-error correlation that runs through the mean. Validation set. Dotted verticals mark the enriched (0.26) and hit (0.52) "
           "thresholds. The GP-Molformer panel is omitted: after relabelling its scores are almost all below 0.06, so only one bin has "
           "enough molecules.", legend_handles())


if __name__ == "__main__":
    med, noise = fig_allocation()
    print("noise var", noise, "\nmedian latent var", med)
    print("coverage at nominal 90%:", fig_calibration())
    t = table_nlpd_crps()
    print(t.to_string(index=False))
    fig_within_bin()
