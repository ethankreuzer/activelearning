#!/usr/bin/env python3
"""Rerun the Section 4.1 figure/table scripts on the 59,226-molecule reporting half of the screen
(screen_split_v1/report_indices.npy: the part of the 230,887-molecule screen that shares no scaffold
with the 300k train set) instead of the whole screen. The original scripts are not modified.

Mechanism, applied while each script runs unchanged under runpy:
  * pd.read_csv of  .../eval/ampc_val_screen_232k.csv  keeps only the rows at report_indices
    (the eval CSVs are row-aligned with the labelled screen; asserted below).
  * pd.read_csv of  .../eval/ampc_val_screen_232k_acq.csv  (the 45,850-molecule GIBBON acquisition
    slice) keeps the molecules whose SMILES are in the report half, and rescales `weight` within each
    block so that the weighted block total equals the original total times (report block size / full
    block size). Hits and enriched molecules are all kept; only the bulk is subsampled.
  * savefig / to_csv / write_text into a section folder is redirected to _report59k/<section folder>.

Run from the activelearning root:
  .venv/bin/python thesis/ch4-surrogate-model/4-1-gaussian-process/run_report59k.py [script ...]
"""
import re
import sys
from pathlib import Path

import matplotlib.figure
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTROOT = HERE / "_report59k"
SPLIT = Path.home() / "finetune_minimol/data/surrogate_v1/screen_split_v1"
REP = np.sort(np.load(SPLIT / "report_indices.npy"))
LABELS = Path.cwd() / "data/ampc_val_screen_232k_labelled.csv"
SCRIPTS = ["make_section_4_1_3_fit.py", "make_section_4_1_4_uncertainty.py", "make_section_4_1_5_gibbon.py",
           "make_section_4_1_5_gibbon_drivers.py", "make_section_4_1_5_gibbon_plane.py",
           "make_section_4_1_6_configs_exact.py", "make_section_4_1_6_configs_variational.py"]

labels_smiles = pd.read_csv(LABELS, usecols=["SMILES"])["SMILES"].to_numpy()
REP_SMILES = set(labels_smiles[REP])
stats = {"full": 0, "acq": 0, "redirected": 0}
_read_csv = pd.read_csv
_block_ref = {}  # block -> (full count, report count), filled on first full read


def _subset_acq(df: pd.DataFrame) -> pd.DataFrame:
    keep = df[df["SMILES"].isin(REP_SMILES)].copy()
    for b, (n_full, n_rep) in _block_ref.items():
        m_all, m_keep = (df["block"] == b), (keep["block"] == b)
        target = df.loc[m_all, "weight"].sum() * n_rep / n_full
        keep.loc[m_keep, "weight"] *= target / keep.loc[m_keep, "weight"].sum()
    return keep.reset_index(drop=True)


GIBBON_SCRIPTS = {"make_section_4_1_5_gibbon.py", "make_section_4_1_5_gibbon_drivers.py",
                  "make_section_4_1_5_gibbon_plane.py"}
GIBBON_ARMS = {"n20000_on_pinned": "exact", "n20000_pll_on_s10000": "pll", "n20000_elbo_on_s10000": "elbo"}
GIBBON_ROOT = Path.cwd() / "outputs/ampc/gibbon_report59k"
gibbon_mode = {"on": False}


def gibbon_path(p):
    """In gibbon mode, the acquisition slice of a chosen arm becomes that arm's full report-half scoring
    (outputs/ampc/gibbon_report59k, from jobs/gibbon_report_half_mila.sh), and the Prior set the same run's
    rescoring of it, so every panel shares one acquisition."""
    parts = Path(p).parts
    if "eval" not in parts or parts[-1] not in ("ampc_val_screen_232k_acq.csv", "gp_molformer_set.csv"):
        return None
    arm = parts[parts.index("eval") - 1]
    if arm not in GIBBON_ARMS:
        return None
    f = "ampc_val_screen_232k_report.csv" if parts[-1].endswith("_acq.csv") else "gp_molformer_set.csv"
    return GIBBON_ROOT / GIBBON_ARMS[arm] / "eval" / f


def read_csv(path, *args, **kwargs):
    if gibbon_mode["on"] and gibbon_path(str(path)) is not None:
        stats["gibbon"] = stats.get("gibbon", 0) + 1
        return _read_csv(gibbon_path(str(path)), *args, **kwargs)
    p = str(path)
    name = Path(p).name
    if "/eval/" not in p or name not in ("ampc_val_screen_232k.csv", "ampc_val_screen_232k_acq.csv"):
        return _read_csv(path, *args, **kwargs)
    assert not {"nrows", "skiprows", "chunksize"} & set(kwargs), kwargs
    usecols = kwargs.pop("usecols", None)
    df = _read_csv(path, *args, **kwargs)
    if name == "ampc_val_screen_232k.csv":
        assert len(df) == len(labels_smiles) and (df["SMILES"].to_numpy() == labels_smiles).all(), "eval CSV not aligned"
        if not _block_ref:
            full = df["block"].value_counts()
            rep = df.iloc[REP]["block"].value_counts()
            _block_ref.update({b: (int(full[b]), int(rep[b])) for b in full.index})
        df = df.iloc[REP].reset_index(drop=True)
        stats["full"] += 1
    else:
        if not _block_ref:
            read_csv(Path(p).with_name("ampc_val_screen_232k.csv"), usecols=["SMILES", "block"])
        df = _subset_acq(df)
        stats["acq"] += 1
    return df[list(usecols)] if usecols is not None else df


def redirect(path):
    path = Path(path)
    try:
        rel = path.resolve().relative_to(HERE)
    except ValueError:
        return path
    if rel.parts[0] == "_report59k" or len(rel.parts) < 2:
        return path
    new = OUTROOT / rel
    new.parent.mkdir(parents=True, exist_ok=True)
    stats["redirected"] += 1
    return new


def eff_support(k, ds):
    """exp(entropy) of the normalised GIBBON values of every molecule of the set, from the report-half run."""
    from activelearning.surrogate.eval_metrics import score_degeneracy
    f = "ampc_val_screen_232k_report.csv" if ds == "val" else "gp_molformer_set.csv"
    d = _read_csv(GIBBON_ROOT / k / "eval" / f, usecols=["score_gibbon_value"])
    return float(score_degeneracy(d.score_gibbon_value.to_numpy())["effective_support"])


_savefig = matplotlib.figure.Figure.savefig
_to_csv = pd.DataFrame.to_csv
_write_text = Path.write_text
pd.read_csv = read_csv
matplotlib.figure.Figure.savefig = lambda self, fname, *a, **k: _savefig(self, redirect(fname), *a, **k)
pd.DataFrame.to_csv = lambda self, path=None, *a, **k: _to_csv(self, redirect(path) if path is not None else path, *a, **k)
Path.write_text = lambda self, *a, **k: _write_text(redirect(self), *a, **k)

if __name__ == "__main__":
    todo = sys.argv[1:] or SCRIPTS
    for s in todo:
        print(f"=== {s}", flush=True)
        sys.path.insert(0, str(HERE))
        src = (HERE / s).read_text()
        # the NLPD/CRPS table cross-checks its recomputed numbers against the stored full-screen ones;
        # that check cannot hold on a subset
        src = re.sub(r"^(\s*)assert abs\(.*$", r"\1pass  # full-screen cross-check disabled (report half)", src, flags=re.M)
        # Panel titles: the report half is the thesis's Test set, so relabel every literal that
        # names the set. The unpatched scripts keep saying "Validation", which is what the whole
        # 230,887-molecule held-out screen is still called where those outputs are used.
        src = src.replace('"Validation (acquisition slice)"', '"Test"').replace('"Validation', '"Test')
        gibbon_mode["on"] = s in GIBBON_SCRIPTS
        if gibbon_mode["on"]:
            src = src.replace("200_037", "52_916")  # bulk molecules in the report half: every one is present, so weight 1
            src = src.replace("float(r[f'{ds}_gibbon_value_effective_support'])", "eff_support(k, ds)")
        g = {"__name__": "__main__", "__file__": str(HERE / s), "eff_support": eff_support}
        exec(compile(src, str(HERE / s), "exec"), g)
    print(stats)
