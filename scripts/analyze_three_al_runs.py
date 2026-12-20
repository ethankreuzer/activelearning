"""Explain the per-round hit yield of the three surrogate AL runs.

Three questions, answered per run and per round from the saved artifacts:

1. Why does the ExactGP arm out-yield the ELBO arm? Compare the acquisition
   surface each fit produces over the same kind of generated pool: ``gp_mean``,
   ``gp_std`` and ``log_gibbon`` quantiles, the tail weight of ``log_gibbon``,
   and the resulting underflow of the acquisition values.
2. What separates a round that finds thousands of hits from one that finds
   none? Classify every docked molecule into the chemical families the hits
   come from, and report selection share, within-family hit rate, scaffold
   count and dock-failure rate beside the acquisition statistics.
3. Is the within-batch acquisition informative at all? Compute the rank AUC of
   ``log_gibbon`` and of ``gp_mean`` against the hit label among the 5,000
   docked molecules of each round.

It also reports how many hits are in the 232k validation set, matching on
canonical SMILES with stereochemistry removed, because the docked molecules
carry no stereocentres while most validation rows do.

Reads only files under a run directory plus the validation CSV; writes a tidy
CSV, a text report and figures into ``analyze_three_al_runs/``. Run it through
``jobs/analyze_three_al_runs.sh``; RDKit over ~341k molecules is too heavy for
a login node.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

LOGGER = logging.getLogger("analyze_three_al_runs")

HIT_PPROP = 5.0

# The families the hits actually come from, read off the round-1 to round-5
# selections of all three runs. Both are aryl sulfonamides; they differ in the
# group ortho to the sulfonyl, which is what the docking score responds to.
FAMILY_SMARTS = {
    # O=S(=O)(Nc1ccccc1)c1cc(Cl)cc(Cl)c1O and its decorations.
    "phenol_aryl_sulfonamide": "[OX2H]-c:c-[SX4](=O)(=O)-[NX3]",
    # O=C(O)c1sccc1S(=O)(=O)NCc1ccccc1 and its decorations.
    "aryl_acid_sulfonamide": "[CX3](=O)[OX2H1]-c:c-[SX4](=O)(=O)-[NX3]",
}
OTHER_SMARTS = {
    "any_sulfonamide": "[SX4](=O)(=O)[NX3]",
    "any_phenol": "[OX2H]-c",
    "any_carboxylic_acid": "[CX3](=O)[OX2H1]",
}

RUN_ARMS = ("exact", "elbo", "switching")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("outputs/ampc/single_fidelity_al"),
        help="Directory holding the al-10x5000-<arm>-seed42 run directories.",
    )
    parser.add_argument(
        "--run-template",
        default="al-10x5000-{arm}-seed42",
        help="Run directory name, with {arm} substituted.",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(RUN_ARMS),
        help="Surrogate arms to analyze.",
    )
    parser.add_argument(
        "--validation-csv",
        type=Path,
        default=Path("data/ampc_val_screen_232k_labelled.csv"),
        help="Validation set to intersect the hits with; needs a SMILES column.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analyze_three_al_runs"),
        help="Where the CSV, report and figures are written.",
    )
    parser.add_argument(
        "--skip-validation-overlap",
        action="store_true",
        help="Skip the 232k intersection, which dominates the runtime.",
    )
    return parser.parse_args()


def canonical_flat(smiles: str) -> str | None:
    """Canonical SMILES with stereochemistry removed, or None if unparsable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def scaffold_of(mol: Chem.Mol) -> str:
    """Murcko scaffold SMILES, empty when the molecule has no ring system."""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:  # noqa: BLE001 - RDKit raises bare exceptions here.
        return ""
    return Chem.MolToSmiles(scaffold) if scaffold is not None else ""


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC of ``scores`` against a boolean ``labels``, by the rank-sum identity.

    Returns NaN unless both classes are present. Ties get their mid-rank, so a
    score that carries no information gives exactly 0.5.
    """
    positives = int(labels.sum())
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Mid-rank for ties.
    sorted_scores = scores[order]
    start = 0
    for index in range(1, sorted_scores.size + 1):
        if index == sorted_scores.size or sorted_scores[index] != sorted_scores[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    rank_sum = ranks[labels].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def quantiles(values: np.ndarray, probs: tuple[float, ...]) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {f"p{int(p * 100)}": float("nan") for p in probs}
    computed = np.quantile(finite, probs)
    return {f"p{int(p * 100)}": float(v) for p, v in zip(probs, computed)}


def load_round(run_dir: Path, round_index: int) -> pd.DataFrame | None:
    """Pool-level scored samples for one round, or None when absent."""
    path = (
        run_dir
        / "artifacts"
        / "acquisition"
        / "general"
        / f"round_{round_index:04d}"
        / "scored_samples.csv"
    )
    if not path.exists():
        return None
    usecols = [
        "x",
        "log_gibbon",
        "selected",
        "gp_mean",
        "gp_std",
        "gp_total_std",
        "y",
        "dock3_failure_reason",
        "dock3_pprop",
    ]
    frame = pd.read_csv(path, usecols=lambda c: c in usecols, low_memory=False)
    frame["round"] = round_index
    return frame


def family_matchers() -> dict[str, Chem.Mol]:
    patterns: dict[str, Chem.Mol] = {}
    for name, smarts in {**FAMILY_SMARTS, **OTHER_SMARTS}.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            raise ValueError(f"bad SMARTS for {name}: {smarts}")
        patterns[name] = pattern
    return patterns


def annotate_docked(frame: pd.DataFrame, patterns: dict[str, Chem.Mol]) -> pd.DataFrame:
    """Add family flags, scaffold, heavy-atom count and flat SMILES in place."""
    flat: list[str | None] = []
    scaffolds: list[str] = []
    heavy: list[int] = []
    flags = {name: [] for name in patterns}
    for smiles in frame["x"].astype(str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            flat.append(None)
            scaffolds.append("")
            heavy.append(-1)
            for name in patterns:
                flags[name].append(False)
            continue
        heavy.append(mol.GetNumHeavyAtoms())
        for name, pattern in patterns.items():
            flags[name].append(mol.HasSubstructMatch(pattern))
        scaffolds.append(scaffold_of(mol))
        Chem.RemoveStereochemistry(mol)
        flat.append(Chem.MolToSmiles(mol))
    annotated = frame.copy()
    annotated["flat_smiles"] = flat
    annotated["scaffold"] = scaffolds
    annotated["heavy_atoms"] = heavy
    for name, values in flags.items():
        annotated[name] = values
    primary = []
    for _, row in annotated.iterrows():
        if row["aryl_acid_sulfonamide"]:
            primary.append("aryl_acid_sulfonamide")
        elif row["phenol_aryl_sulfonamide"]:
            primary.append("phenol_aryl_sulfonamide")
        elif row["any_sulfonamide"]:
            primary.append("other_sulfonamide")
        else:
            primary.append("other")
    annotated["family"] = primary
    return annotated


def load_validation_flat(path: Path) -> set[str]:
    frame = pd.read_csv(path, usecols=["SMILES"])
    LOGGER.info("Canonicalizing %d validation molecules.", len(frame))
    flat: set[str] = set()
    for index, smiles in enumerate(frame["SMILES"].astype(str)):
        canonical = canonical_flat(smiles)
        if canonical is not None:
            flat.add(canonical)
        if (index + 1) % 50000 == 0:
            LOGGER.info("  %d/%d", index + 1, len(frame))
    LOGGER.info("Validation set: %d unique stereo-free structures.", len(flat))
    return flat


def analyze_run(
    arm: str,
    run_dir: Path,
    patterns: dict[str, Chem.Mol],
    validation_flat: set[str] | None,
) -> tuple[list[dict], pd.DataFrame]:
    rows: list[dict] = []
    docked_frames: list[pd.DataFrame] = []
    seen_hits: set[str] = set()
    seen_scaffolds: set[str] = set()
    for round_index in range(1, 21):
        pool = load_round(run_dir, round_index)
        if pool is None:
            continue
        LOGGER.info("[%s] round %d: %d pool rows", arm, round_index, len(pool))
        log_gibbon = pool["log_gibbon"].to_numpy(dtype=np.float64)
        gp_mean = pool["gp_mean"].to_numpy(dtype=np.float64)
        gp_std = pool["gp_std"].to_numpy(dtype=np.float64)

        selected_mask = pool["selected"].astype(bool).to_numpy()
        docked = pool.loc[selected_mask].copy()
        if docked.empty:
            continue
        docked = annotate_docked(docked, patterns)
        docked["arm"] = arm

        pprop = pd.to_numeric(docked["dock3_pprop"], errors="coerce").to_numpy()
        failed = docked["dock3_failure_reason"].notna() & (
            docked["dock3_failure_reason"].astype(str).str.len() > 0
        )
        is_hit = np.isfinite(pprop) & (pprop >= HIT_PPROP)
        docked["is_hit"] = is_hit

        hit_flat = {
            value
            for value, hit in zip(docked["flat_smiles"], is_hit)
            if hit and isinstance(value, str)
        }
        new_hits = hit_flat - seen_hits
        seen_hits |= new_hits

        hit_scaffolds = {
            value
            for value, hit in zip(docked["scaffold"], is_hit)
            if hit and isinstance(value, str) and value
        }
        new_scaffolds = hit_scaffolds - seen_scaffolds
        seen_scaffolds |= new_scaffolds

        pool_lg = quantiles(log_gibbon, (0.5, 0.9, 0.99, 1.0))
        row = {
            "arm": arm,
            "round": round_index,
            "pool_size": int(len(pool)),
            "docked": int(len(docked)),
            "dock_failures": int(failed.sum()),
            "dock_failure_rate": float(failed.mean()),
            "hits": int(is_hit.sum()),
            "unique_hits_new": len(new_hits),
            "unique_hits_cumulative": len(seen_hits),
            "hit_scaffolds": len(hit_scaffolds),
            "hit_scaffolds_new": len(new_scaffolds),
            "hit_scaffolds_cumulative": len(seen_scaffolds),
            "docked_scaffolds": int(
                docked.loc[docked["scaffold"].astype(bool), "scaffold"].nunique()
            ),
            "heavy_atoms_median": float(np.median(docked["heavy_atoms"])),
            "tiny_molecules_le10_heavy": int((docked["heavy_atoms"] <= 10).sum()),
            # Question 2: family composition of the batch and its hit rate.
            "pool_log_gibbon_p50": pool_lg["p50"],
            "pool_log_gibbon_p99": pool_lg["p99"],
            "pool_log_gibbon_max": pool_lg["p100"],
            "pool_log_gibbon_spread_p99_p50": pool_lg["p99"] - pool_lg["p50"],
            "pool_log_gibbon_tail_max_p99": pool_lg["p100"] - pool_lg["p99"],
            "pool_gp_mean_p50": float(np.nanmedian(gp_mean)),
            "pool_gp_mean_p99": quantiles(gp_mean, (0.99,))["p99"],
            "pool_gp_std_p50": float(np.nanmedian(gp_std)),
            # Question 3: is the acquisition informative within the batch?
            "auc_log_gibbon_vs_hit": rank_auc(
                docked["log_gibbon"].to_numpy(dtype=np.float64), is_hit
            ),
            "auc_gp_mean_vs_hit": rank_auc(
                docked["gp_mean"].to_numpy(dtype=np.float64), is_hit
            ),
        }
        for family in (
            "phenol_aryl_sulfonamide",
            "aryl_acid_sulfonamide",
            "other_sulfonamide",
            "other",
        ):
            in_family = (docked["family"] == family).to_numpy()
            row[f"selected_{family}"] = int(in_family.sum())
            row[f"hits_{family}"] = int((in_family & is_hit).sum())
            row[f"hit_rate_{family}"] = (
                float((in_family & is_hit).sum() / in_family.sum())
                if in_family.sum()
                else float("nan")
            )
        if validation_flat is not None:
            row["hits_in_validation"] = sum(
                1 for value in hit_flat if value in validation_flat
            )
            row["new_hits_in_validation"] = sum(
                1 for value in new_hits if value in validation_flat
            )
        rows.append(row)
        docked_frames.append(
            docked[
                [
                    "arm",
                    "round",
                    "x",
                    "flat_smiles",
                    "scaffold",
                    "heavy_atoms",
                    "family",
                    "is_hit",
                    "log_gibbon",
                    "gp_mean",
                    "gp_std",
                    "dock3_pprop",
                ]
            ]
        )
    combined = (
        pd.concat(docked_frames, ignore_index=True) if docked_frames else pd.DataFrame()
    )
    return rows, combined


def make_figures(summary: pd.DataFrame, out_dir: Path) -> None:
    arms = list(summary["arm"].unique())
    colors = {"exact": "#1b7837", "elbo": "#762a83", "switching": "#2166ac"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0][0]
    for arm in arms:
        part = summary[summary["arm"] == arm]
        ax.plot(
            part["round"],
            part["hits"],
            marker="o",
            label=arm,
            color=colors.get(arm),
        )
    ax.set_xlabel("round")
    ax.set_ylabel("hits (pProp >= 5)")
    ax.set_title("Hits per round")
    ax.legend()

    ax = axes[0][1]
    for arm in arms:
        part = summary[summary["arm"] == arm]
        ax.scatter(
            part["selected_phenol_aryl_sulfonamide"]
            + part["selected_aryl_acid_sulfonamide"],
            part["hits"],
            label=arm,
            color=colors.get(arm),
        )
    ax.set_xlabel("molecules selected from the two hit families")
    ax.set_ylabel("hits")
    ax.set_title("Hits track how much of the batch is in-family")
    ax.legend()

    ax = axes[1][0]
    for arm in arms:
        part = summary[summary["arm"] == arm]
        ax.plot(
            part["round"],
            part["pool_log_gibbon_p50"],
            marker="o",
            label=arm,
            color=colors.get(arm),
        )
    ax.set_xlabel("round")
    ax.set_ylabel("pool median log GIBBON")
    ax.set_title("Acquisition surface of each fit")
    ax.legend()

    ax = axes[1][1]
    for arm in arms:
        part = summary[summary["arm"] == arm]
        ax.scatter(
            part["pool_log_gibbon_p50"],
            part["hits"],
            label=arm,
            color=colors.get(arm),
        )
    ax.set_xlabel("pool median log GIBBON")
    ax.set_ylabel("hits")
    ax.set_title("A more negative surface yields fewer hits")
    ax.legend()

    fig.tight_layout()
    path = out_dir / "three_al_runs_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote %s", path)

    fig, ax = plt.subplots(figsize=(7, 5))
    for arm in arms:
        part = summary[summary["arm"] == arm]
        ax.plot(
            part["round"],
            part["auc_log_gibbon_vs_hit"],
            marker="o",
            label=f"{arm}: log GIBBON",
            color=colors.get(arm),
        )
        ax.plot(
            part["round"],
            part["auc_gp_mean_vs_hit"],
            marker="s",
            linestyle="--",
            label=f"{arm}: gp_mean",
            color=colors.get(arm),
            alpha=0.5,
        )
    ax.axhline(0.5, color="black", linewidth=0.8)
    ax.set_xlabel("round")
    ax.set_ylabel("AUC against the hit label, within the docked batch")
    ax.set_title("Is the surrogate informative inside the batch it chose?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out_dir / "within_batch_auc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote %s", path)


def write_report(summary: pd.DataFrame, docked: pd.DataFrame, out_dir: Path) -> None:
    lines: list[str] = ["Three surrogate AL runs: per-round hit yield", ""]
    for arm in summary["arm"].unique():
        part = summary[summary["arm"] == arm]
        lines.append(f"== {arm}")
        columns = [
            "round",
            "hits",
            "unique_hits_new",
            "hit_scaffolds_new",
            "selected_phenol_aryl_sulfonamide",
            "hit_rate_phenol_aryl_sulfonamide",
            "selected_aryl_acid_sulfonamide",
            "hit_rate_aryl_acid_sulfonamide",
            "dock_failure_rate",
            "tiny_molecules_le10_heavy",
            "pool_log_gibbon_p50",
            "auc_log_gibbon_vs_hit",
        ]
        if "hits_in_validation" in part.columns:
            columns.append("hits_in_validation")
        lines.append(part[columns].to_string(index=False, float_format="%.3f"))
        lines.append("")

    if not docked.empty:
        lines.append("== Hit scaffolds, most frequent first (all arms pooled)")
        hits = docked[docked["is_hit"]]
        counts = hits["scaffold"].value_counts().head(15)
        for scaffold, count in counts.items():
            lines.append(f"{count:6d}  {scaffold}")
        lines.append("")
        lines.append("== Hits per family (all arms pooled)")
        lines.append(hits["family"].value_counts().to_string())
        lines.append("")
        lines.append("== Unique hit structures vs unique hit scaffolds, per arm")
        for arm in docked["arm"].unique():
            part = hits[hits["arm"] == arm]
            structures = part["flat_smiles"].nunique()
            scaffolds = part.loc[part["scaffold"].astype(bool), "scaffold"].nunique()
            lines.append(
                f"{arm}: {structures} structures across {scaffolds} Murcko scaffolds"
            )

    path = out_dir / "three_al_runs_report.txt"
    path.write_text("\n".join(lines) + "\n")
    LOGGER.info("Wrote %s", path)
    print("\n".join(lines))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    patterns = family_matchers()
    validation_flat = (
        None
        if args.skip_validation_overlap
        else load_validation_flat(args.validation_csv)
    )

    all_rows: list[dict] = []
    all_docked: list[pd.DataFrame] = []
    for arm in args.arms:
        run_dir = args.runs_dir / args.run_template.format(arm=arm)
        if not run_dir.is_dir():
            LOGGER.warning("No run directory for %s at %s; skipping.", arm, run_dir)
            continue
        rows, docked = analyze_run(arm, run_dir, patterns, validation_flat)
        all_rows.extend(rows)
        if not docked.empty:
            all_docked.append(docked)

    if not all_rows:
        raise SystemExit("No rounds analyzed; check --runs-dir and --run-template.")

    summary = pd.DataFrame(all_rows)
    summary_path = args.out_dir / "per_round_summary.csv"
    summary.to_csv(summary_path, index=False)
    LOGGER.info("Wrote %s", summary_path)

    docked = (
        pd.concat(all_docked, ignore_index=True) if all_docked else pd.DataFrame()
    )
    if not docked.empty:
        docked_path = args.out_dir / "docked_annotated.csv.gz"
        docked.to_csv(docked_path, index=False, compression="gzip")
        LOGGER.info("Wrote %s", docked_path)

    make_figures(summary, args.out_dir)
    write_report(summary, docked, args.out_dir)


if __name__ == "__main__":
    main()
