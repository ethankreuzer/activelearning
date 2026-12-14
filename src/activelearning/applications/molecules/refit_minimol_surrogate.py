"""MiniMol surrogate that is retrained from scratch every active-learning round.

Scoring is that of the parent, :class:`DeterministicMiniMolSurrogate`: one pass, dropout off. What
changes is :meth:`RefitMiniMolSurrogate.fit`, which trains a new model on the base 300,000
molecules plus everything the run has docked
(:mod:`~activelearning.applications.molecules.minimol_refit`) and loads it.

The surrogate is a function of the observations it is given. Each docked molecule carries the round
it was docked in (``al_round``) and its pProp (``dock3_pprop``); those are the training labels. Both
the prepared rounds and the models are kept under ``refit_dir`` and reused when they exist, so a run
that is started again does not repeat a finished fit.

A refit of the largest configuration needs nearly all of an 80 GB card. The previous model is
dropped first, and the refit runs in a process of its own, which returns its memory when it exits.
"""

from __future__ import annotations

import gc
import logging
import multiprocessing
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from activelearning.applications.molecules.mc_dropout_minimol import (
    DeterministicMiniMolSurrogate,
)
from activelearning.applications.molecules.minimol_refit import (
    RefitHyperparameters,
    refit,
)
from activelearning.applications.molecules.minimol_refit_data import prepare_round
from activelearning.utils.types import Observation

__all__ = ["RefitMiniMolSurrogate"]

_logger = logging.getLogger(__name__)


class RefitMiniMolSurrogate(DeterministicMiniMolSurrogate):
    """Deterministic MiniMol surrogate refitted each round with fixed hyperparameters.

    Parameters
    ----------
    hyperparameters_path : Path or str
        YAML file of a :class:`RefitHyperparameters`, used unchanged in every round.
    refit_dir : Path or str
        The run's own directory for ``docked_NNNN/`` and ``model_NNNN/``, where ``NNNN`` is the
        last docked round in them.
    data_dir, cache_dir : Path or str
        The base data and its graph cache; see
        :mod:`~activelearning.applications.molecules.minimol_refit_data`.
    initial_state_path : Path or str, optional
        Checkpoint already trained on the base set with these hyperparameters, used until there is
        a docked round. Without it the first round trains that model too.
    refit_seed : int
        Seed of every refit.
    num_workers : int
        Data-loading processes of a refit.
    **kwargs
        Those of :class:`DeterministicMiniMolSurrogate`, except ``state_path``. Without
        ``noise_std``, each model's own RMSE on ``y`` over the validation molecules is used.
    """

    def __init__(
        self,
        *,
        hyperparameters_path: Path | str,
        refit_dir: Path | str,
        data_dir: Path | str,
        cache_dir: Path | str,
        initial_state_path: Path | str | None = None,
        refit_seed: int = 0,
        num_workers: int = 4,
        **kwargs: Any,
    ) -> None:
        self.hyperparameters = RefitHyperparameters(
            **yaml.safe_load(Path(hyperparameters_path).read_text())
        )
        self.refit_dir = Path(refit_dir)
        self.data_dir, self.cache_dir = Path(data_dir), Path(cache_dir)
        self.initial_state_path = None if initial_state_path is None else Path(initial_state_path)
        self.refit_seed, self.num_workers = int(refit_seed), int(num_workers)
        self._fit_seconds: float | None = None
        self._fit_metrics: dict[str, int | float] = {}
        super().__init__(
            state_path=self.initial_state_path or self._model_dir(0) / "final.pt", **kwargs
        )
        self._estimates_noise = self.noise_std is None

    def fit(self, observations: Iterable[Observation]) -> None:
        """Train on the base set plus every docked observation, and load the result."""
        started = time.perf_counter()
        self._fit_metrics = {}
        rounds = _docked_by_round(observations)
        self._release()
        directories: list[Path] = []
        for number, docked in sorted(rounds.items()):
            directory = self.refit_dir / f"docked_{number:04d}"
            _in_own_process(
                prepare_round,
                [o.x for o in docked],
                [o.metadata["dock3_pprop"] for o in docked],
                directory,
                data_dir=self.data_dir,
                package_path=self.package_path,
                earlier=list(directories),
                seed=number,
            )
            directories.append(directory)
        if not rounds and self.initial_state_path is not None:
            self._check_initial_state()
            self.state_path = self.initial_state_path
        else:
            out = self._model_dir(max(rounds, default=0))
            meta = _in_own_process(
                refit,
                self.hyperparameters,
                out,
                data_dir=self.data_dir,
                cache_dir=self.cache_dir,
                package_path=self.package_path,
                docked=directories,
                seed=self.refit_seed,
                num_workers=self.num_workers,
                device=str(self.device),
            )
            self.state_path = out / "final.pt"
            self._fit_metrics = _metrics(meta)
        self._load()
        if self._estimates_noise:
            self.noise_std = self._validation_rmse()
            _logger.info("Noise standard deviation on y for this model: %.4f.", self.noise_std)
        self._fit_seconds = time.perf_counter() - started

    def get_fit_profiling(self) -> Mapping[str, float]:
        """Return the wall time of the latest fit, loading included."""
        if self._fit_seconds is None:
            return {}
        return {"profiling/surrogate/minimol_refit_s": self._fit_seconds}

    def drain_round_diagnostics(
        self, *, include_figures: bool, max_points: int
    ) -> tuple[dict[str, int | float], dict[str, Any]]:
        """Return the latest refit's training-set size and validation scores."""
        _ = include_figures, max_points
        metrics, self._fit_metrics = self._fit_metrics, {}
        return metrics, {}

    def _model_dir(self, number: int) -> Path:
        return self.refit_dir / f"model_{number:04d}"

    def _release(self) -> None:
        """Drop the loaded model and hand unused GPU memory back to the device."""
        self._model = None
        self._trunk_module = None
        self._pool_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            _logger.info(
                "GPU memory still held by this process during the refit: %.2f GB.",
                torch.cuda.memory_reserved() / 1e9,
            )

    def _validation_rmse(self) -> float:
        """The loaded model's RMSE on ``y`` over the validation molecules.

        A deterministic model has no spread of its own, so this is its total standard deviation.
        """
        frame = pd.read_csv(self.data_dir / "val.csv")
        predicted = self.to_y_double(self.sample_pprop(frame["smiles"].tolist(), 1)[0])
        true = self.to_y_double(frame["pprop"].to_numpy(dtype=np.float64))
        return float(np.sqrt(np.mean((predicted - true) ** 2)))

    def _check_initial_state(self) -> None:
        """Refuse a starting checkpoint trained with other hyperparameters."""
        saved = torch.load(self.initial_state_path, map_location="cpu", weights_only=False)["args"]
        wanted = self.hyperparameters.model_dump()
        wanted["hidden_dim"] = wanted.pop("head_width")
        wrong = {
            name: (saved[name], value)
            for name, value in wanted.items()
            if name in saved and saved[name] != value
        }
        if wrong:
            raise ValueError(
                f"{self.initial_state_path} was not trained with these hyperparameters "
                f"(saved, configured): {wrong}."
            )


def _docked_by_round(
    observations: Iterable[Observation],
) -> dict[int, list[Observation]]:
    """Group the docked observations by the round they were docked in.

    An observation without ``al_round`` belongs to the initial data, which the base set replaces.
    """
    rounds: dict[int, list[Observation]] = defaultdict(list)
    for observation in observations:
        metadata = observation.metadata or {}
        if "al_round" not in metadata:
            continue
        if "dock3_pprop" not in metadata:
            raise ValueError(
                "RefitMiniMolSurrogate trains on pProp, but a docked observation has no "
                "'dock3_pprop' in its metadata. Use a DOCK3 oracle."
            )
        rounds[int(metadata["al_round"])].append(observation)
    return dict(rounds)


def _metrics(meta: Mapping[str, Any]) -> dict[str, int | float]:
    """The refit's numbers worth a curve over rounds."""
    prefix = "surrogate/minimol_refit"
    metrics: dict[str, int | float] = {
        f"{prefix}/train_rows": meta["train_rows"],
        f"{prefix}/r_tail": meta["r_tail_used"],
        f"{prefix}/best_epoch": meta["best"]["epoch"],
        f"{prefix}/epochs_trained": meta["epochs_trained"],
    }
    for name, value in meta["best"].items():
        if name.startswith("val_"):
            metrics[f"{prefix}/{name}"] = value
    if meta["docked_holdout"]:
        for name, value in meta["docked_holdout"].items():
            metrics[f"{prefix}/docked_holdout_{name}"] = value
    if meta["docked_rounds"]:
        latest = meta["docked_rounds"][-1]
        metrics[f"{prefix}/new_docked_usable"] = latest["usable"]
        metrics[f"{prefix}/new_docked_dropped"] = sum(latest["dropped"].values())
    if meta["peak_gpu_gb"] is not None:
        metrics[f"{prefix}/peak_gpu_gb"] = meta["peak_gpu_gb"]
    return metrics


def _configure_child_logging() -> None:
    from activelearning.main import configure_logging

    configure_logging()


def _in_own_process(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run ``function`` in a fresh interpreter and return its result or raise its error."""
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_configure_child_logging,
    ) as pool:
        return pool.submit(function, *args, **kwargs).result()
