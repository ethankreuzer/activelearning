"""Training data for refitting the MiniMol surrogate: the base set plus each docked round.

Everything lives under one data directory (``data/minimol_refit`` by default)::

    train.csv    smiles, pprop    the 300,000 molecules every refit starts from
    val.csv      smiles, pprop    50,000 screen molecules that pick the epoch; never trained on
    report.csv   smiles, pprop    59,226 screen molecules kept for final numbers; never trained on
    meta.json    their sha256 sums and where they came from

and each active-learning round adds one directory, written once by :func:`prepare_round`::

    docked.csv   smiles, pprop, holdout
    graphs.pt    the molecules' graphs, in that row order
    meta.json    what was dropped and why

``holdout`` marks the 5% of a round kept out of training. Those molecules join ``val.csv`` when a
refit picks its epoch, so that the choice also reflects the chemistry the loop is adding.

pProp is always ``-log10(rank / 1.7e9)``, which ``Dock3Oracle`` records as ``dock3_pprop``. The
``pprop`` column of ``data/gpmolformer_prior_100k_docked.csv`` is on another scale.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from activelearning.applications.molecules.minimol_ampc_encoder import (
    _temporary_sys_path,
)
from activelearning.applications.molecules.minimol_encoder import (
    _graphium_float32_compatibility,
    _minimol_molecule_transform,
)

__all__ = [
    "BAND_EDGES",
    "DockedRound",
    "GraphRows",
    "Graphs",
    "band_of",
    "load_base",
    "load_rounds",
    "prepare_round",
    "scaled_r_tail",
    "stratified_holdout",
]

_logger = logging.getLogger(__name__)

#: Lower edges of every pProp band but the first, which has no lower bound.
BAND_EDGES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
#: Molecules at or above this are the tail, which is oversampled.
TAIL_EDGE = 3.5
#: Molecules at or above this are hits.
HIT_EDGE = 5.0
HOLDOUT_FRACTION = 0.05
_FEATURIZE_CHUNK = 25_000


def band_of(pprop: Any) -> np.ndarray:
    """Band index per molecule, 0 (below 0.5) to ``len(BAND_EDGES)`` (hits)."""
    pprop = np.asarray(pprop, dtype=np.float64)
    if not np.isfinite(pprop).all():
        raise ValueError("pProp must be finite to assign bands.")
    return np.searchsorted(BAND_EDGES, pprop, side="right")


def scaled_r_tail(r_tail: float, base_pprop: Any, pprop: Any) -> float:
    """Carry ``r_tail`` from the set it was tuned on to the current training set.

    Proportional to the number of bulk molecules per tail molecule, so the tail keeps the same
    share of an epoch as it fills. Never below 1: the tail is not undersampled.
    """

    def bulk_per_tail(values: Any) -> float:
        values = np.asarray(values, dtype=np.float64)
        tail = int((values >= TAIL_EDGE).sum())
        if not tail:
            raise ValueError(f"No molecule at pProp >= {TAIL_EDGE}, so there is no tail.")
        return (len(values) - tail) / tail

    return max(1.0, float(r_tail) * bulk_per_tail(pprop) / bulk_per_tail(base_pprop))


def stratified_holdout(
    pprop: Any, fraction: float = HOLDOUT_FRACTION, seed: int = 0
) -> np.ndarray:
    """Boolean mask of ``fraction`` of the rows, each pProp band in proportion.

    Takes every ``1 / fraction``-th of the rows, sorted by band and shuffled within it, from a
    random start, so no band is off by more than one molecule.
    """
    pprop = np.asarray(pprop, dtype=np.float64)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}.")
    mask = np.zeros(len(pprop), dtype=bool)
    if fraction == 0 or not len(pprop):
        return mask
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(pprop)), band_of(pprop)))
    step = 1.0 / fraction
    picks = np.arange(rng.uniform(0, step), len(pprop), step).astype(np.int64)
    mask[order[picks]] = True
    return mask


# -- graphs ---------------------------------------------------------------------------


class Graphs:
    """Graphs stored concatenated with a slice index; ``graphs[i]`` rebuilds one."""

    def __init__(self, data: Any, slices: Any) -> None:
        self._data, self._slices = data, slices
        self._len = len(next(iter(slices.values()))) - 1

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int) -> Any:
        from torch_geometric.data.separate import separate

        if not 0 <= index < self._len:
            raise IndexError(f"Index {index} is out of range for {self._len} graphs.")
        return separate(
            cls=self._data.__class__,
            batch=self._data,
            idx=index,
            slice_dict=self._slices,
            decrement=False,
        )


class GraphRows(Dataset):
    """``(graph, target, position)`` over chosen rows of several graph stores, end to end."""

    def __init__(
        self, parts: Sequence[tuple[Graphs, np.ndarray]], target: np.ndarray
    ) -> None:
        self._stores = [graphs for graphs, _ in parts]
        self._part = np.concatenate(
            [np.full(len(rows), i, dtype=np.int64) for i, (_, rows) in enumerate(parts)]
        )
        self._row = np.concatenate([np.asarray(rows, dtype=np.int64) for _, rows in parts])
        self._target = np.asarray(target, dtype=np.float64)
        if len(self._target) != len(self._row):
            raise ValueError(f"{len(self._target)} targets for {len(self._row)} graphs.")

    def __len__(self) -> int:
        return len(self._row)

    def __getitem__(self, i: int) -> tuple[Any, float, int]:
        return self._stores[self._part[i]][int(self._row[i])], self._target[i], int(i)


def featurize(smiles: Sequence[str], package_path: Path | str) -> tuple[list[Any], np.ndarray]:
    """Return the graphs of the molecules graphium can read, and a mask of which those are."""
    with _temporary_sys_path(Path(package_path).expanduser().resolve()):
        import importlib

        trunk_module = importlib.import_module("minimol_ampc.trunk")
    with _graphium_float32_compatibility():
        trunk = trunk_module.MiniMolTrunk(accelerator="cpu")
    trunk.datamodule.smiles_transformer = functools.partial(
        _minimol_molecule_transform, **trunk.datamodule.featurization
    )
    graphs: list[Any] = []
    ok: list[bool] = []
    for start in range(0, len(smiles), _FEATURIZE_CHUNK):
        chunk = list(smiles[start : start + _FEATURIZE_CHUNK])
        # A molecule that fails comes back as the error text in place of a graph.
        features, _ = trunk.datamodule._featurize_molecules(chunk)
        good = [not isinstance(feature, str) for feature in features]
        graphs.extend(
            trunk_module.cast_features([f for f, keep in zip(features, good) if keep])
        )
        ok.extend(good)
        _logger.info("Featurized %d of %d molecule(s).", len(ok), len(smiles))
    return graphs, np.asarray(ok, dtype=bool)


def _save_graphs(graphs: list[Any], path: Path) -> None:
    from torch_geometric.data import InMemoryDataset

    # Several runs may build the same cache at once, so the temporary name is this process's.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(InMemoryDataset.collate(graphs), temporary)
    os.replace(temporary, path)


def _load_graphs(path: Path) -> Graphs:
    return Graphs(*torch.load(path, map_location="cpu", weights_only=False))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# -- the base set ---------------------------------------------------------------------


def load_base(
    name: str, data_dir: Path | str, cache_dir: Path | str, package_path: Path | str
) -> tuple[Graphs, np.ndarray]:
    """Return the graphs and pProp of ``train`` or ``val``, checked against ``meta.json``.

    The graphs are read from ``<cache_dir>/<name>-<hash of the CSV>.pt`` and are built there the
    first time, which takes some minutes for the 300,000 training molecules.
    """
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    path = data_dir / f"{name}.csv"
    digest = sha256(path)
    recorded = json.loads((data_dir / "meta.json").read_text())["files"][path.name]["sha256"]
    if digest != recorded:
        raise ValueError(f"{path} is not the file {data_dir / 'meta.json'} describes.")
    frame = pd.read_csv(path)
    store = graph_cache_path(cache_dir, name, digest)
    if not store.exists():
        _logger.info("Building %s.", store)
        graphs, ok = featurize(frame["smiles"].tolist(), package_path)
        if not ok.all():
            raise ValueError(f"{int((~ok).sum())} molecule(s) of {path} cannot be featurized.")
        cache_dir.mkdir(parents=True, exist_ok=True)
        _save_graphs(graphs, store)
    graphs = _load_graphs(store)
    if len(graphs) != len(frame):
        raise ValueError(f"{store} holds {len(graphs)} graphs for {len(frame)} molecules.")
    return graphs, frame["pprop"].to_numpy(dtype=np.float64)


def graph_cache_path(cache_dir: Path | str, name: str, digest: str) -> Path:
    """Where the graphs of a CSV with this sha256 are kept."""
    return Path(cache_dir) / f"{name}-{digest[:12]}.pt"


# -- docked rounds --------------------------------------------------------------------


class DockedRound:
    """One prepared round: ``graphs``, with ``smiles``, ``pprop``, ``holdout`` in row order."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        if sha256(self.path / "docked.csv") != self.meta["docked_sha256"]:
            raise ValueError(f"{self.path / 'docked.csv'} changed after it was prepared.")
        frame = pd.read_csv(self.path / "docked.csv")
        self.graphs = _load_graphs(self.path / "graphs.pt")
        if len(self.graphs) != len(frame):
            raise ValueError(f"{path}: {len(self.graphs)} graphs for {len(frame)} molecules.")
        self.smiles = frame["smiles"].to_numpy()
        self.pprop = frame["pprop"].to_numpy(dtype=np.float64)
        self.holdout = frame["holdout"].to_numpy(dtype=bool)


def load_rounds(paths: Iterable[Path | str]) -> list[DockedRound]:
    """Load prepared rounds, refusing a molecule that is in two of them."""
    rounds = [DockedRound(path) for path in paths]
    if rounds:
        smiles = np.concatenate([docked.smiles for docked in rounds])
        if len(np.unique(smiles)) != len(smiles):
            raise ValueError(
                "A molecule is in more than one docked round: a round was given twice, or "
                "prepared without naming the earlier ones."
            )
    return rounds


def canonical(smiles: Any) -> str | None:
    """Canonical SMILES, or ``None`` if RDKit cannot read it."""
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None or not molecule.GetNumAtoms():
        return None
    return Chem.MolToSmiles(molecule)


def select_rows(
    frame: pd.DataFrame, trained: set[str | None], unseen: set[str | None]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the usable rows of ``frame`` (smiles, pprop) and how many were dropped, by reason.

    ``trained`` and ``unseen`` are canonical SMILES already in the training set, and reserved for
    validation and reporting.
    """
    dropped = dict.fromkeys(
        ("no_pprop", "unreadable", "repeated", "already_in_training", "in_val_or_report"), 0
    )
    keep, seen = [], set()
    for smiles, pprop in zip(frame["smiles"], frame["pprop"]):
        key = canonical(smiles)
        reason = (
            "no_pprop" if not np.isfinite(pprop)
            else "unreadable" if key is None
            else "repeated" if key in seen
            else "already_in_training" if key in trained
            else "in_val_or_report" if key in unseen
            else None
        )
        if reason is None:
            seen.add(key)
        else:
            dropped[reason] += 1
        keep.append(reason is None)
    return frame[np.asarray(keep, dtype=bool)].reset_index(drop=True), dropped


def prepare_round(
    smiles: Sequence[str],
    pprop: Sequence[float],
    out: Path | str,
    *,
    data_dir: Path | str,
    package_path: Path | str,
    earlier: Sequence[Path | str] = (),
    fraction: float = HOLDOUT_FRACTION,
    seed: int = 0,
) -> dict[str, Any]:
    """Write one round's directory from everything it docked, and return its metadata.

    Dropped: molecules without a finite pProp (failed docking), that RDKit or graphium cannot
    read, or that repeat one in this round, the training set, an earlier round, ``val.csv`` or
    ``report.csv``. Matching is on canonical SMILES. A directory that holds a ``meta.json`` is
    finished; it is returned as it is and never rewritten, and refused if it was prepared from
    other molecules.
    """
    out, data_dir = Path(out), Path(data_dir)
    digest = hashlib.sha256(
        "\n".join(f"{s},{float(p)!r}" for s, p in zip(smiles, pprop, strict=True)).encode()
    ).hexdigest()
    if (out / "meta.json").exists():
        meta = json.loads((out / "meta.json").read_text())
        if meta["input_sha256"] != digest:
            raise ValueError(f"{out} was prepared from other molecules than it is given now.")
        return meta
    frame = pd.DataFrame({
        "smiles": [str(s) for s in smiles],
        "pprop": pd.to_numeric(pd.Series(list(pprop), dtype=object), errors="coerce"),
    })
    n_docked = len(frame)

    def keys(path: Path) -> set[str | None]:
        return {canonical(s) for s in pd.read_csv(path, usecols=["smiles"])["smiles"]}

    trained = keys(data_dir / "train.csv")
    for path in earlier:
        trained |= keys(Path(path) / "docked.csv")
    unseen = keys(data_dir / "val.csv") | keys(data_dir / "report.csv")
    frame, dropped = select_rows(frame, trained, unseen)
    graphs, ok = featurize(frame["smiles"].tolist(), package_path)
    dropped["not_featurized"] = int((~ok).sum())
    frame = frame[ok].reset_index(drop=True)
    if not len(frame) or len(frame) != len(graphs):
        raise ValueError(f"No usable molecule among the {n_docked} docked: {dropped}.")
    frame["holdout"] = stratified_holdout(frame["pprop"], fraction, seed).astype(int)

    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "docked.csv", index=False)
    _save_graphs(graphs, out / "graphs.pt")
    meta = {
        "docked": n_docked,
        "usable": len(frame),
        "holdout": int(frame["holdout"].sum()),
        "dropped": dropped,
        "holdout_fraction": fraction,
        "seed": seed,
        "earlier": [str(path) for path in earlier],
        "input_sha256": digest,
        "docked_sha256": sha256(out / "docked.csv"),
    }
    # Written last and by rename: its presence is what marks the round as finished.
    temporary = out / "meta.json.tmp"
    temporary.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(temporary, out / "meta.json")
    _logger.info("Prepared %s: %s", out, meta)
    return meta
