"""Refit the MiniMol surrogate from scratch on the current training set.

What an active-learning round does with its labels: the published MiniMol trunk and a new head are
trained on the base 300,000 molecules plus every docked round, with hyperparameters fixed before
the loop starts. Nothing carries over from the previous round's model.

The training procedure is the one the hyperparameters were swept with (W&B sweep ``dndcgj8s``):

* batches are drawn at fixed rates: once per epoch for a molecule below pProp 3.5, ``r_tail`` times
  at or above it;
* loss = MSE + ``w_pair`` * (pairwise distance) + ``w_std`` * (spread match), on z-scored pProp;
* the head trains alone for ``freeze_epochs``, then everything, each phase on its own cosine;
* learning rates are the swept bases times ``sqrt(batch_size / 12288)``;
* the epoch kept is the one with the best objective: the mean true pProp of the 5,000 molecules
  predicted highest, minus the mean absolute bias over the pProp bands.

Two things move as the set grows. ``r_tail`` is rescaled
(:func:`~activelearning.applications.molecules.minimol_refit_data.scaled_r_tail`), and the docked
holdout joins the validation set for choosing the epoch, each molecule counted
``docked_val_weight`` times. The z-score stays that of the base set, so the target does not move.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field
from torch import nn
from torch.utils.data import DataLoader

from activelearning.applications.molecules.minimol_ampc_encoder import (
    _temporary_sys_path,
)
from activelearning.applications.molecules.minimol_encoder import (
    _graphium_float32_compatibility,
)
from activelearning.applications.molecules.minimol_refit_data import (
    BAND_EDGES,
    HIT_EDGE,
    TAIL_EDGE,
    GraphRows,
    band_of,
    load_base,
    load_rounds,
    scaled_r_tail,
)

__all__ = ["RateBatches", "RefitHyperparameters", "refit", "selection_scores"]

_logger = logging.getLogger(__name__)

#: Batch size the learning rates and ``pair_samples`` are given at.
REFERENCE_BATCH = 12288
#: Depth of the ranking the objective scores.
TOP_K = 5000
#: Breaks ties between equal predictions at random but the same way every time.
_TIE_SEED = 20261211
_TRUNK_DROPOUT_SCOPES = ("pre_nn", "pre_nn_edges", "gnn")


class RefitHyperparameters(BaseModel):
    """One configuration of the training procedure. ``base_*`` are unscaled learning rates."""

    model_config = {"extra": "forbid", "frozen": True}

    batch_size: int = Field(ge=2)
    head_layers: int = Field(ge=1)
    head_width: int = Field(ge=1)
    head_dropout: float = Field(ge=0.0, lt=1.0)
    trunk_dropout: float = Field(ge=0.0, lt=1.0)
    base_trunk: float = Field(gt=0.0)
    base_head: float = Field(gt=0.0)
    r_tail: float = Field(ge=1.0)
    w_pair: float = Field(ge=0.0)
    w_std: float = Field(ge=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    eta_min: float = Field(default=1e-8, ge=0.0)
    freeze_epochs: int = Field(default=5, ge=0)
    unfrozen_epochs: int = Field(default=40, ge=1)
    patience: int = Field(default=10, ge=1)
    pair_samples: int = Field(default=10000, ge=2)
    pair_tail_share: float = Field(default=0.2, ge=0.0, le=1.0)
    docked_val_weight: int = Field(default=3, ge=1)


# -- batches --------------------------------------------------------------------------


class _Queue:
    """Cycles through one band in shuffled order, reshuffling each time it runs out."""

    def __init__(self, members: np.ndarray, rng: np.random.Generator) -> None:
        self.rng = rng
        self.order = rng.permutation(members)
        self.next = 0

    def take(self, k: int) -> np.ndarray:
        """Return the next ``k`` members, all distinct (``k`` is at most the band size)."""
        head = self.order[self.next : self.next + k]
        self.next += len(head)
        short = k - len(head)
        if short == 0:
            return head
        # Members already in this batch go to the back of the new order, so none repeats.
        order = self.rng.permutation(self.order)
        used = np.isin(order, head)
        self.order = np.concatenate([order[~used], order[used]])
        self.next = short
        return np.concatenate([head, self.order[:short]])


class RateBatches:
    """Batch sampler that shows each molecule a fixed number of times per epoch.

    Once below pProp 3.5 and ``r_tail`` times at or above it. A band's places per batch are
    fractional; the remainder is carried between batches and epochs, so the rates are exact on
    average and no molecule appears twice in a batch.
    """

    def __init__(self, pprop: Any, batch_size: int, r_tail: float, seed: int = 0) -> None:
        bands = band_of(pprop)
        first_tail = BAND_EDGES.index(TAIL_EDGE) + 1
        self.batch_size = int(batch_size)
        self.sizes = np.bincount(bands, minlength=len(BAND_EDGES) + 1)
        rates = np.where(np.arange(len(self.sizes)) < first_tail, 1.0, float(r_tail))
        # Rounded up, so a batch holds at most batch_size molecules.
        self.n_batches = max(1, math.ceil(float((rates * self.sizes).sum()) / batch_size))
        self.shares = rates * self.sizes / self.n_batches
        if (self.shares > self.sizes + 1e-9).any():
            raise ValueError(
                f"r_tail {r_tail:g} is above the {self.n_batches} batches of an epoch, so a "
                "molecule would have to appear twice in one batch."
            )
        self.molecules_per_batch = float(self.shares.sum())
        self.rng = np.random.default_rng(seed)
        self.queues = [
            _Queue(np.flatnonzero(bands == b), self.rng) if n else None
            for b, n in enumerate(self.sizes)
        ]
        self._credit = np.zeros(len(self.sizes), dtype=np.float64)
        self._biggest = int(np.argmax(self.shares))

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.n_batches):
            self._credit += self.shares
            take = np.minimum(np.floor(self._credit + 1e-9), self.sizes).astype(np.int64)
            # Bands round separately and can overshoot together: hand places back, largest
            # band first. The credit is settled afterwards, so the rates stay exact.
            while int(take.sum()) > self.batch_size:
                live = np.flatnonzero(take >= 1)
                take[live[np.argmax(take[live])]] -= 1
            if take.sum() < 2:  # the pairwise term needs a pair
                take[self._biggest] += 2 - int(take.sum())
            self._credit -= take
            batch = np.concatenate([
                queue.take(int(k))
                for queue, k in zip(self.queues, take)
                if queue is not None and k > 0
            ])
            self.rng.shuffle(batch)
            yield batch.tolist()


def _collate(items: Sequence[tuple[Any, float, int]]) -> tuple[Any, torch.Tensor, torch.Tensor]:
    from torch_geometric.data import Batch

    graphs, target, position = zip(*items)
    batch = Batch.from_data_list(list(graphs))
    return (
        {"features": batch, "batch_indices": batch.batch},
        torch.tensor(target, dtype=torch.float32),
        torch.tensor(position, dtype=torch.long),
    )


# -- loss -----------------------------------------------------------------------------


def _sample_pairs(
    is_tail: torch.Tensor, n_pairs: int, tail_share: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw index pairs at a fixed mix: ``tail_share`` tail-tail, the rest split evenly.

    With replacement, never a molecule with itself. A type the batch cannot form gives its share
    to the first type it can.
    """
    mask = is_tail.detach().cpu().bool().reshape(-1)
    tail, bulk = torch.nonzero(mask).reshape(-1), torch.nonzero(~mask).reshape(-1)
    tail_tail = int(round(tail_share * n_pairs))
    bulk_tail = min(int(round((1.0 - tail_share) / 2 * n_pairs)), n_pairs - tail_tail)
    want = [n_pairs - tail_tail - bulk_tail, bulk_tail, tail_tail]
    feasible = [len(bulk) >= 2, len(bulk) >= 1 and len(tail) >= 1, len(tail) >= 2]
    spare = sum(n for n, possible in zip(want, feasible) if not possible)
    want = [n if possible else 0 for n, possible in zip(want, feasible)]
    want[feasible.index(True)] += spare

    def draw(pool: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        first = pool[torch.randint(len(pool), (k,), generator=generator)]
        step = torch.randint(1, len(pool), (k,), generator=generator)
        return first, pool[(torch.searchsorted(pool, first) + step) % len(pool)]

    # The order of the draws is the sweep's, so that a seed reproduces its models.
    parts = []
    if want[0]:
        parts.append(draw(bulk, want[0]))
    if want[2]:
        parts.append(draw(tail, want[2]))
    if want[1]:
        parts.append((
            bulk[torch.randint(len(bulk), (want[1],), generator=generator)],
            tail[torch.randint(len(tail), (want[1],), generator=generator)],
        ))
    i, j = (torch.cat(side).to(is_tail.device) for side in zip(*parts))
    return i, j


def _loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    hp: RefitHyperparameters,
    tail_edge: float,
    n_pairs: int,
    generator: torch.Generator,
) -> torch.Tensor:
    mse = nn.functional.mse_loss(prediction, target)
    spread = (prediction.std(unbiased=False) - target.std(unbiased=False)) ** 2
    i, j = _sample_pairs(target >= tail_edge, n_pairs, hp.pair_tail_share, generator)
    pair = ((prediction[i] - prediction[j]) - (target[i] - target[j])).abs().mean()
    return mse + hp.w_pair * pair + hp.w_std * spread


# -- choosing the epoch ---------------------------------------------------------------


def selection_scores(true: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return the objective, its two terms, and the hits among the top 5,000 predictions."""
    shuffle = np.random.default_rng(_TIE_SEED).permutation(len(predicted))
    order = shuffle[np.argsort(-predicted[shuffle], kind="stable")]
    top = true[order[:TOP_K]]
    bands = band_of(true)
    bias = [abs(float((predicted - true)[bands == b].mean())) for b in np.unique(bands)]
    return {
        "objective": float(top.mean()) - float(np.mean(bias)),
        "top5000_mean_pprop": float(top.mean()),
        "band_mean_abs_bias": float(np.mean(bias)),
        "hits_in_top5000": int((top >= HIT_EDGE).sum()),
    }


@torch.no_grad()
def _predict(model: Any, loader: DataLoader, stats: dict[str, Any], device: Any) -> np.ndarray:
    """Predicted pProp for every row of the loader's dataset, in order, dropout off."""
    model.eval()
    out = np.full(len(loader.dataset), np.nan)
    for batch, _, position in loader:
        values = model(model.trunk.to_device(batch, device)).float().cpu().numpy()
        out[position.numpy()] = values
    if not np.isfinite(out).all():
        raise RuntimeError(f"{int((~np.isfinite(out)).sum())} prediction(s) are not finite.")
    return out * stats["std"] + stats["mean"]


# -- training -------------------------------------------------------------------------


def _learning_rates(epoch: int, hp: RefitHyperparameters) -> tuple[float, float]:
    """``(trunk, head)`` rates for a 1-indexed epoch; each phase anneals to ``eta_min``."""
    frozen = epoch <= hp.freeze_epochs
    start, length = (0, hp.freeze_epochs) if frozen else (hp.freeze_epochs, hp.unfrozen_epochs)
    scale = math.sqrt(hp.batch_size / REFERENCE_BATCH)

    def anneal(base: float) -> float:
        if length <= 1:
            return base
        t = (epoch - start - 1) / (length - 1)
        return hp.eta_min + (base - hp.eta_min) * (1 + math.cos(math.pi * t)) / 2

    return (0.0 if frozen else anneal(hp.base_trunk * scale)), anneal(hp.base_head * scale)


def _max_pool(x: torch.Tensor, batch: torch.Tensor, size: int | None = None) -> torch.Tensor:
    """Maximum over each graph's nodes, the gradient going to one node per maximum.

    What ``global_max_pool`` computes through ``torch_scatter``, whose maximum has no CUDA kernel
    in the CPU build this project installs. PyTorch's own ``amax`` runs, but splits the gradient
    between tied nodes, which is not how the hyperparameters were tuned.
    """
    size = int(batch.max()) + 1 if size is None else size
    index = batch.view(-1, 1).expand_as(x)
    with torch.no_grad():
        highest = x.new_zeros(size, x.shape[1]).scatter_reduce_(
            0, index, x, "amax", include_self=False
        )
        rows = torch.arange(len(x), device=x.device).view(-1, 1).expand_as(x)
        rows = rows.masked_fill(x != highest[batch], -1)
        winner = rows.new_full((size, x.shape[1]), -1).scatter_reduce_(0, index, rows, "amax")
    return x.gather(0, winner)


def _build_model(hp: RefitHyperparameters, package_path: Path, device: torch.device) -> Any:
    """The published trunk with the configured dropout, and a new head."""
    with _temporary_sys_path(package_path):
        trunk_module, head_module, model_module = (
            importlib.import_module(f"minimol_ampc.{name}") for name in ("trunk", "head", "model")
        )
    with _graphium_float32_compatibility():
        trunk = trunk_module.MiniMolTrunk(accelerator="gpu" if device.type == "cuda" else "cpu")
    trunk_module.global_max_pool = _max_pool
    # Importing graphium switches torch to `file_system` sharing, whose manager process can time
    # out in the middle of a fit.
    torch.multiprocessing.set_sharing_strategy("file_descriptor")
    dropouts = [
        module
        for scope in _TRUNK_DROPOUT_SCOPES
        for module in getattr(trunk, scope).modules()
        if isinstance(module, nn.Dropout)
    ]
    if not dropouts:
        raise RuntimeError("No trunk dropout module was found; the rate was not applied.")
    for module in dropouts:
        module.p = hp.trunk_dropout
    head = head_module.MLPHead(
        in_dim=512,
        hidden_dims=(hp.head_width,) * hp.head_layers,
        out_dim=1,
        activation="gelu",
        dropout=hp.head_dropout,
        norm="layer",
    )
    return model_module.MiniMolRegressor(trunk, head).to(device)


def refit(
    hp: RefitHyperparameters,
    out: Path | str,
    *,
    data_dir: Path | str,
    cache_dir: Path | str,
    package_path: Path | str,
    docked: Sequence[Path | str] = (),
    seed: int = 0,
    num_workers: int = 4,
    device: str | None = None,
) -> dict[str, Any]:
    """Train from scratch on the base set plus the ``docked`` rounds, and write ``<out>/final.pt``.

    The checkpoint is the one ``DeterministicMiniMolSurrogate`` loads. ``<out>/meta.json`` is
    written after it, so a directory holding one is finished: it is returned without training,
    which is what lets an interrupted run be started again. One trained with other
    hyperparameters, another seed or other rounds is refused.

    Returns
    -------
    dict
        The contents of ``meta.json``: the epoch kept, its scores, and what was trained on.
    """
    out, package_path = Path(out), Path(package_path).expanduser().resolve()
    if (out / "meta.json").exists() and (out / "final.pt").exists():
        meta = json.loads((out / "meta.json").read_text())
        rounds_now = [json.loads((Path(d) / "meta.json").read_text()) for d in docked]
        if (
            meta["hyperparameters"] != hp.model_dump()
            or meta["seed"] != seed
            or [d["docked_sha256"] for d in meta["docked_rounds"]]
            != [d["docked_sha256"] for d in rounds_now]
        ):
            raise ValueError(f"{out} holds a model trained with other settings or other rounds.")
        _logger.info("%s is already trained.", out)
        return meta
    started = time.perf_counter()
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_graphs, train_pprop = load_base("train", data_dir, cache_dir, package_path)
    val_graphs, val_pprop = load_base("val", data_dir, cache_dir, package_path)
    rounds = load_rounds(docked)
    stats = {
        "strategy": "zscore",
        "mean": float(train_pprop.mean()),
        "std": float(train_pprop.std()),
        "min": float(train_pprop.min()),
        "max": float(train_pprop.max()),
    }

    def normalize(values: Any) -> Any:
        return (values - stats["mean"]) / stats["std"]

    fit_pprop = np.concatenate([train_pprop, *(d.pprop[~d.holdout] for d in rounds)])
    r_tail = scaled_r_tail(hp.r_tail, train_pprop, fit_pprop)
    batches = RateBatches(fit_pprop, hp.batch_size, r_tail, seed)
    fit_parts = [(train_graphs, np.arange(len(train_graphs)))]
    fit_parts += [(d.graphs, np.flatnonzero(~d.holdout)) for d in rounds]
    # The frozen slice first, then the docked holdout; the latter only helps choose the epoch.
    n_frozen = len(val_pprop)
    val_parts = [(val_graphs, np.arange(n_frozen))]
    val_parts += [(d.graphs, np.flatnonzero(d.holdout)) for d in rounds]
    all_val_pprop = np.concatenate([val_pprop, *(d.pprop[d.holdout] for d in rounds)])
    n_held = len(all_val_pprop) - n_frozen
    union = np.concatenate([
        np.arange(n_frozen),
        np.repeat(np.arange(n_frozen, n_frozen + n_held), hp.docked_val_weight),
    ])

    model = _build_model(hp, package_path, target_device)
    optimizer = torch.optim.AdamW(
        model.param_groups(trunk_lr=0.0, head_lr=0.0, weight_decay=hp.weight_decay)
    )
    groups = {group["name"]: group for group in optimizer.param_groups}
    train_loader = DataLoader(
        GraphRows(fit_parts, normalize(fit_pprop)),
        batch_sampler=batches,
        collate_fn=_collate,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        GraphRows(val_parts, np.zeros(len(all_val_pprop))),
        batch_size=hp.batch_size,
        collate_fn=_collate,
        num_workers=num_workers,
        # Its own stream: iterating a loader draws from torch's global one, which would let
        # validation change the dropout masks of the next epoch.
        generator=torch.Generator(),
    )
    n_pairs = max(2, round(hp.pair_samples * round(batches.molecules_per_batch, 1)
                           / REFERENCE_BATCH))
    pair_rng = torch.Generator().manual_seed(seed)
    tail_edge = float(normalize(TAIL_EDGE))
    _logger.info(
        "Refitting MiniMol on %d molecules (%d docked in %d round(s), %d more held out): "
        "%d batches of %.0f per epoch, r_tail %.4g (tuned at %.4g).",
        len(fit_pprop), len(fit_pprop) - len(train_pprop), len(rounds), n_held,
        len(batches), batches.molecules_per_batch, r_tail, hp.r_tail,
    )

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"objective": -math.inf}
    patience_best, stale = -math.inf, 0
    for epoch in range(1, hp.freeze_epochs + hp.unfrozen_epochs + 1):
        epoch_started = time.perf_counter()
        trunk_lr, head_lr = _learning_rates(epoch, hp)
        groups["trunk"]["lr"], groups["head"]["lr"] = trunk_lr, head_lr
        for parameter in model.trunk.parameters():
            parameter.requires_grad_(epoch > hp.freeze_epochs)
        model.train()
        total, seen = 0.0, 0
        for batch, target, _ in train_loader:
            batch = model.trunk.to_device(batch, target_device)
            target = target.to(target_device)
            loss = _loss(model(batch), target, hp, tail_edge, n_pairs, pair_rng)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(target)
            seen += len(target)
        predicted = _predict(model, val_loader, stats, target_device)
        frozen = selection_scores(val_pprop, predicted[:n_frozen])
        chosen_on = (
            selection_scores(all_val_pprop[union], predicted[union]) if n_held else frozen
        )["objective"]
        row = {
            "epoch": epoch,
            "train_loss": total / seen,
            "selection_objective": chosen_on,
            **{f"val_{name}": value for name, value in frozen.items()},
            "seconds": round(time.perf_counter() - epoch_started, 1),
        }
        history.append(row)
        if chosen_on > best["objective"]:
            best = {
                "objective": chosen_on,
                "row": row,
                "predicted": predicted,
                "state": {k: v.detach().to("cpu", copy=True)
                          for k, v in model.state_dict().items()},
            }
        _logger.info(
            "Refit epoch %d: loss %.6f, val objective %.4f (top %.3f - bias %.3f)%s%s, %.0fs.",
            epoch, row["train_loss"], frozen["objective"], frozen["top5000_mean_pprop"],
            frozen["band_mean_abs_bias"],
            f", with docked holdout {chosen_on:.4f}" if n_held else "",
            " <- best" if best["row"] is row else "", row["seconds"],
        )
        if chosen_on > patience_best + 1e-6:
            patience_best, stale = chosen_on, 0
        else:
            stale += 1
        if stale >= hp.patience:
            break

    out.mkdir(parents=True, exist_ok=True)
    settings = hp.model_dump() | {
        "hidden_dim": hp.head_width, "head_activation": "gelu", "head_norm": "layer"
    }
    temporary = out / "final.pt.tmp"
    torch.save({"model": best["state"], "norm_stats": stats, "args": settings}, temporary)
    os.replace(temporary, out / "final.pt")

    held_error = best["predicted"][n_frozen:] - all_val_pprop[n_frozen:]
    meta = {
        "hyperparameters": hp.model_dump(),
        "seed": seed,
        "train_rows": len(fit_pprop),
        "docked_rounds": [{"path": str(d.path), **d.meta} for d in rounds],
        "r_tail_used": r_tail,
        "best": best["row"],
        "epochs_trained": len(history),
        "docked_holdout": {
            "n": n_held,
            "rmse": float(np.sqrt(np.mean(held_error**2))),
            "bias": float(held_error.mean()),
        } if n_held else None,
        "norm_stats": stats,
        "history": history,
        "versions": {"torch": torch.__version__},
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if target_device.type == "cuda" else None,
        "seconds": round(time.perf_counter() - started, 1),
    }
    temporary = out / "meta.json.tmp"
    temporary.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(temporary, out / "meta.json")
    _logger.info("Wrote %s: epoch %d of %d, val objective %.4f.", out / "final.pt",
                 best["row"]["epoch"], len(history), best["row"]["val_objective"])
    return meta
