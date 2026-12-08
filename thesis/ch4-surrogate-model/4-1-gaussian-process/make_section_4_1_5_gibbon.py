#!/usr/bin/env python3
"""Section 3.4 (restructured): GIBBON acquisition behaviour of the three chosen surrogates.

Surrogates: ExactGP (prior on), PLL (prior on, 10k steps), ELBO (prior on, 10k steps); n=20,000.
Sets: Validation (the 45,850-molecule acquisition slice, as in the old figures) and Prior (GP-Molformer).
Writes only into restructured/4-1-5-log-gibbon-distribution/. Log GIBBON is plotted as saved (no log-score floor).

Outputs
  fig3_4_1_top100_enrichment.png
  fig3_4_2_effective_support.png
  fig3_4_2_log_gibbon_distribution.png

Run from the repo root:
  .venv/bin/python thesis/ch4-surrogate-model/4-1-gaussian-process/make_section_4_1_5_gibbon.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_chapter_figures as old  # noqa: E402  (constants and theme only)
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE))
import gpmol_labels  # noqa: E402
from activelearning.surrogate.eval_metrics import acquisition_enrichment  # noqa: E402

plt = old.plt
AMPC = old.AMPC
OUT = HERE / "4-1-5-log-gibbon-distribution"
OUT.mkdir(parents=True, exist_ok=True)

SURR = {
    "exact": ("ExactGP", "n20000_on_pinned", "exact_gp_sweep", "exact_gp_sweep_results.csv"),
    "pll": ("PLL, 10k steps", "n20000_pll_on_s10000", "variational_gp_sweep", "variational_gp_sweep_results.csv"),
    "elbo": ("ELBO, 10k steps", "n20000_elbo_on_s10000", "variational_gp_sweep", "variational_gp_sweep_results.csv"),
}
SETS = [("val", "Validation (acquisition slice)"), ("gpmol", "Prior (GP-Molformer)")]
FILES = {"val": old.ACQ_FILE["val"], "gpmol": old.ACQ_FILE["gpmol"]}  # Validation uses the acquisition slice
COL = old.FAM_COL
NOTE = ("20k training molecules, lengthscale prior on; PLL and ELBO at 10,000 steps. Validation statistics come from the "
        "45,850-molecule acquisition slice of the 232k library; GP-Molformer uses the full set.")


def row(key):
    _, arm, _, csv = SURR[key]
    r = pd.read_csv(AMPC / csv).query("arm == @arm")
    assert len(r) == 1, key
    return r.iloc[0]


def handles(kind="patch"):
    from matplotlib.patches import Patch
    if kind == "patch":
        return [Patch(facecolor=COL[k], edgecolor="black", label=SURR[k][0]) for k in SURR]
    return [Line2D([], [], marker="o", ls="", ms=11, color=COL[k], label=SURR[k][0]) for k in SURR]


def finish(fig, name, title, note, hs):
    w, h = fig.get_size_inches()
    nl = len(note) // 160 + 1
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, (0.35 + 0.42 + 0.2 * nl) / h, 1, 1))
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.2 * nl / h + 0.02))
    fig.text(0.01, 0.08 / h, note, fontsize=10.5, color="#444444", va="bottom", ha="left", wrap=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bar_figure(col_suffix, ylabel, name, title, note, *, log=False, ref=None, fmt="{:.2f}", suffix=""):
    vals = {(k, ds): float(row(k)[f"{ds}_{col_suffix}"]) for k in SURR for ds, _ in SETS}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    for ax, (ds, dname) in zip(axes, SETS):
        for i, k in enumerate(SURR):
            v = vals[(k, ds)]
            ax.bar(i, v, width=0.62, color=COL[k], edgecolor="black", linewidth=1.2, zorder=3)
            ax.annotate(fmt.format(v) + suffix, (i, v), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=13, fontweight="bold")
        if ref is not None:
            ax.axhline(ref[0], color="#888888", ls="--", lw=1.6, zorder=2)
        ax.set_xticks(range(len(SURR)))
        ax.set_xticklabels([SURR[k][0].replace(", ", ",\n") for k in SURR])
        ax.set_xlim(-0.6, 2.6)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(0.7, max(v for (k, d), v in vals.items() if d == ds) * 3)
        else:
            ax.set_ylim(0, max(v for (k, d), v in vals.items() if d == ds) * 1.25)
        ax.tick_params(axis="y", labelleft=True)
        old.lab(ax, "", ylabel, dname)
        ax._no_axes_labels = True  # tick labels name the surrogate
    finish(fig, name, title, note, handles())
    return vals


def fig_enrichment():
    return bar_figure("gibbon_value_top100_enrichment", "GIBBON top-100 enrichment\n(picks ÷ pool mean)",
                      "fig3_4_1_top100_enrichment.png",
                      "Figure 3.4.1 — GIBBON top-100 enrichment, three surrogates",
                      "Enrichment = mean true docking score of the 100 molecules GIBBON ranks highest ÷ mean over the whole set; "
                      "1× (dashed line) is a random pick. " + NOTE, ref=(1, "no enrichment (1×)"), suffix="×")


def fig_support():
    return bar_figure("gibbon_value_effective_support", "Effective support\n(# molecules sharing the score, log)",
                      "fig3_4_2_effective_support.png",
                      "Figure 3.4.2 — How many molecules carry the GIBBON acquisition mass, three surrogates",
                      "Effective support = exp(entropy) of the normalised acquisition scores; 1 (dashed line) means all the mass sits on a "
                      "single molecule. " + NOTE, log=True, ref=(1, "1 molecule"), fmt="{:,.1f}")


def fig_log_distribution():
    """Violins of log GIBBON. Whole Validation is rebuilt from the acquisition slice by weighting each sampled bulk molecule."""
    n_bulk_full = 200_037  # bulk (block 0) molecules in the 230,887-molecule Validation set
    half = 0.22
    panels = [("val", False, "Validation set"), ("val", True, "Validation, pProp ≥ 3.5"), ("gpmol", False, "Prior set")]
    medians = {}
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.linewidth": 0.8, "grid.linewidth": 0.5}):
        fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.4), sharey=True, layout="constrained")
        hi_all, lo_all = 0.0, np.inf
        for ax, (ds, top_only, title) in zip(axes, panels):
            for i, k in enumerate(SURR):
                _, arm, sweep, _ = SURR[k]
                cols = ["score_gibbon_log"] + (["block"] if ds == "val" else [])
                d = pd.read_csv(AMPC / sweep / arm / "eval" / f"{FILES[ds]}.csv", usecols=cols).dropna()
                weight = np.ones(len(d))
                if ds == "val":
                    bulk = (d.block == 0).to_numpy()
                    if top_only:
                        d, weight = d[~bulk], weight[~bulk]
                    else:
                        weight[bulk] = n_bulk_full / bulk.sum()
                mag = -d.score_gibbon_log.to_numpy()
                assert (mag > 0).all()
                hi_all, lo_all = max(hi_all, mag.max()), min(lo_all, mag.min())
                u = np.log10(mag)  # full range: the violin reaches the best molecule
                grid = np.linspace(u.min(), u.max(), 300)
                dens = gaussian_kde(u, bw_method=0.15, weights=weight)(grid)
                w = half * np.sqrt(dens / dens.max())  # sqrt width keeps the sparse tail visible
                # light tint with a coloured outline
                ax.fill_betweenx(10 ** grid, i - w, i + w, facecolor=COL[k], alpha=0.18, linewidth=0, zorder=2)
                ax.fill_betweenx(10 ** grid, i - w, i + w, facecolor="none", edgecolor=COL[k], linewidth=1.1, zorder=3)
                order = np.argsort(mag)
                cum = np.cumsum(weight[order]) / weight.sum()
                med = float(mag[order][np.searchsorted(cum, 0.5)])
                medians[(k, title)] = med
                ax.hlines(med, i - 0.08, i + 0.08, color=COL[k], linewidth=1.5, zorder=5)  # short slit at the median
                ax.annotate(f"−{med:,.0f}", (i + half, med), xytext=(1, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=6)
            ax.set_yscale("log")
            ax.set_xticks(range(len(SURR)))
            ax.set_xticklabels([SURR[k][0].split(",")[0] for k in SURR], fontsize=7)
            ax.set_xlim(-0.4, 2.75)
            ax.set_title(title, fontsize=8.5)
        axes[0].set_ylim(hi_all * 1.3, lo_all / 1.3)  # inverted: best at the top, one scale for all panels
        axes[0].yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        axes[0].yaxis.set_minor_locator(NullLocator())
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"−{t:,.0f}"))
        axes[0].set_ylabel("Log GIBBON")
        fig.savefig(OUT / "fig3_4_2_log_gibbon_distribution.png", dpi=400)
    plt.close(fig)
    print("wrote fig3_4_2_log_gibbon_distribution.png")
    return medians


def top100_enrichment(key, ds):
    """Top-100 enrichment of the GIBBON value score, recomputed from the eval file (GP-Molformer with corrected labels)."""
    _, arm, sweep, _ = SURR[key]
    cols = ["y", "score_gibbon_value"] + (["SMILES"] if ds == "gpmol" else [])
    d = pd.read_csv(AMPC / sweep / arm / "eval" / f"{FILES[ds]}.csv", usecols=cols)
    if ds == "gpmol":
        d = gpmol_labels.with_new_y(d)
    return float(acquisition_enrichment(d.score_gibbon_value.to_numpy(), d.y.to_numpy(), k=100)["top100_enrichment"])


def table_enrichment_support():
    rows = []
    for k in SURR:
        r = row(k)
        rec = {"Surrogate": SURR[k][0]}
        for ds, dname in [("val", "Validation"), ("gpmol", "Prior (GP-Molformer)")]:
            e = top100_enrichment(k, ds)
            if ds == "val":  # must reproduce the sweep CSV; its gpmol column used the stale labels
                assert abs(e - float(r["val_gibbon_value_top100_enrichment"])) < 1e-6, (k, e)
            rec[f"{dname} top-100 enrichment"] = f"{e:.2f}x"
            rec[f"{dname} effective support"] = f"{float(r[f'{ds}_gibbon_value_effective_support']):,.1f}"
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table3_4_1_enrichment_support.csv", index=False)
    cols = list(t.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (OUT / "table3_4_1_enrichment_support.md").write_text("\n".join(md) + "\n")
    return t


if __name__ == "__main__":
    print(table_enrichment_support().to_string(index=False))
    fig_log_distribution()
