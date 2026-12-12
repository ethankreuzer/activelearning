"""MC-dropout MiniMol surrogate: a fine-tuned MiniMol scored with dropout left on.

The model is trained elsewhere (the ``finetune_minimol`` project) to predict z-scored pProp, and
is restored here, never refitted. Each pass is mapped

    network output -> pProp (undo the z-score) -> ``y`` (the hit-rate model, pass by pass)

and the mean and standard deviation are taken over the passes on ``y``. The mapping is not
monotone, so applying it to the mean instead would give different numbers.

The **pProp draws are what is cached and saved**; ``y`` is derived from them pass by pass. This
leaves every ``y``-scale number unchanged while letting a pProp-scale acquisition
(:class:`~activelearning.acquisition.mc_pprop_ucb.MCDropoutPPropUCB`) read the moments on the
network's own output scale, where the dropout spread is not a near-multiple of the prediction.

Two pass counts, for two uses:

* :meth:`MCDropoutMiniMolSurrogate.sample_training` draws ``train_passes`` fresh passes, for the
  training reward and the calibration of its scale.
* :meth:`MCDropoutMiniMolSurrogate.predict` uses ``pool_passes`` passes and keeps them per SMILES,
  so every later reading of the same molecule (the selector's score, ``gp_mean``, ``gp_std``) is
  computed from the same draws.

Passes are computed ``copies`` at a time: ``copies`` copies of a batch go through one forward,
each with its own dropout mask, and the collated batch is cloned before every forward. The model
runs in full precision, also when the caller is inside an autocast region.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import logging
import math
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from activelearning.applications.molecules.hit_rate import HitRateModel
from activelearning.applications.molecules.minimol_ampc_encoder import (
    _temporary_sys_path,
)
from activelearning.applications.molecules.minimol_encoder import (
    _graphium_float32_compatibility,
    _minimol_molecule_transform,
)
from activelearning.surrogate.surrogate import Surrogate
from activelearning.utils.types import Candidate, Observation

__all__ = ["DeterministicMiniMolSurrogate", "MCDropoutMiniMolSurrogate", "pprop_to_y_table"]

_logger = logging.getLogger(__name__)

#: Dropout modules under these trunk attributes take the trained trunk rate. The positional
#: encoders' dropout (``encoder_manager``) keeps its pretrained rate, as in training.
_TRUNK_DROPOUT_SCOPES = ("pre_nn", "pre_nn_edges", "gnn")

#: pProp grid the hit-rate mapping is tabulated on, as in ``finetune_minimol``.
_PPROP_GRID = (-2.0, 12.0, 140_001)

#: Molecules featurized and scored at a time, which bounds the graphs held in memory.
_FEATURIZE_CHUNK = 10_000


def pprop_to_y_table(
    model: HitRateModel, pki_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Tabulate ``pProp -> y`` on a fine grid, for linear interpolation."""
    grid = np.linspace(*_PPROP_GRID)
    table = np.array(
        [model.hit_rate_from_pprop(float(p), pki_threshold) for p in grid]
    )
    if not np.isfinite(table).all():
        raise ValueError("The pProp-to-y table has non-finite values.")
    return grid, table


class MCDropoutMiniMolSurrogate(Surrogate):
    """Restored MiniMol regressor whose uncertainty is the spread of dropout passes.

    Parameters
    ----------
    state_path : Path or str
        Training checkpoint (``model``, ``args``, ``norm_stats``).
    package_path : Path or str
        Directory containing the ``minimol_ampc`` package, which builds the trunk and head.
    hitrate_params, score_pprop_table : Path or str
        Files of the :class:`HitRateModel` that maps pProp to ``y``.
    hitrate_target : str, default="ampc"
        Target to read from ``hitrate_params``.
    pki_threshold : float, default=6.5
        Experimental pKi that counts as a hit.
    train_passes : int, default=50
        Passes per molecule for the training reward and its calibration.
    pool_passes : int, default=100
        Passes per molecule for :meth:`predict`.
    copies : int, default=10
        Passes computed by one forward. Must divide both pass counts.
    batch_size : int, default=64
        Molecules per collated batch, before copying.
    noise_std : float, optional
        Constant noise standard deviation on ``y``, used only for the total standard deviation.
    pool_samples_path : str, optional
        Where :meth:`save_pool_samples` writes a round's pool samples. ``{round}`` is replaced
        by the round number, as in the sampler's log paths.
    """

    #: Fewest passes allowed: a spread needs two.
    _min_passes = 2

    def __init__(
        self,
        *,
        state_path: Path | str,
        package_path: Path | str,
        hitrate_params: Path | str,
        score_pprop_table: Path | str,
        hitrate_target: str = "ampc",
        pki_threshold: float = 6.5,
        train_passes: int = 50,
        pool_passes: int = 100,
        copies: int = 10,
        batch_size: int = 64,
        noise_std: float | None = None,
        pool_samples_path: str | None = None,
        pprop_samples_path: str | None = None,
    ) -> None:
        if copies < 1 or batch_size < 1:
            raise ValueError("copies and batch_size must be at least 1.")
        for name, passes in (("train_passes", train_passes), ("pool_passes", pool_passes)):
            if passes < self._min_passes or passes % copies:
                raise ValueError(
                    f"{name} must be at least {self._min_passes} and a multiple of copies={copies}; "
                    f"got {passes}."
                )
        if noise_std is not None and not (math.isfinite(noise_std) and noise_std >= 0):
            raise ValueError(f"noise_std must be a finite non-negative number; got {noise_std}.")
        self.state_path = Path(state_path).expanduser()
        self.package_path = Path(package_path).expanduser().resolve()
        self.hitrate_params = Path(hitrate_params).expanduser()
        self.score_pprop_table = Path(score_pprop_table).expanduser()
        self.hitrate_target = hitrate_target
        self.pki_threshold = float(pki_threshold)
        self.train_passes = int(train_passes)
        self.pool_passes = int(pool_passes)
        self.copies = int(copies)
        self.batch_size = int(batch_size)
        self.noise_std = None if noise_std is None else float(noise_std)
        self.pool_samples_path = pool_samples_path
        self.pprop_samples_path = pprop_samples_path

        self.checkpoint_sha256: str | None = None
        self.live_dropout_modules = 0
        #: SMILES the featurizer rejected. They are given ``y = 0`` in every pass.
        self.unfeaturized: set[str] = set()
        self._model: nn.Module | None = None
        self._trunk_module: Any = None
        self._stats: Mapping[str, Any] = {}
        self._y_table: tuple[np.ndarray, np.ndarray] | None = None
        self._pool_cache: dict[str, np.ndarray] = {}

    # -- Surrogate contract ---------------------------------------------------

    def updates_from_latest(self) -> bool:
        """Return ``False``: nothing is updated, the checkpoint is used as saved."""
        return False

    def fit(self, observations: Iterable[Observation]) -> None:
        """Restore the checkpoint. The observations are not used for training."""
        self._load()

    def is_fitted(self) -> bool:
        """Return ``True``: the model comes fitted."""
        return True

    def predict(self, candidates: Sequence[Candidate]) -> Mapping[str, Any]:
        """Return the mean and latent standard deviation of ``y`` over ``pool_passes``."""
        return self.predict_encoded(self.encode_candidates(candidates))

    def encode_candidates(self, candidates: Sequence[Candidate]) -> list[str]:
        """Return the SMILES; the model has no separate feature stage."""
        return [str(candidate.x) for candidate in candidates]

    def predict_encoded(
        self, features: Sequence[str], observation_noise: bool = False
    ) -> Mapping[str, Any]:
        """Return mean and standard deviation, adding the constant noise if asked.

        Raises
        ------
        NotImplementedError
            If the total standard deviation is asked for without a ``noise_std``.
        """
        if observation_noise and self.noise_std is None:
            raise NotImplementedError("No noise_std is set, so there is no total standard deviation.")
        mean, std = _moments(self.pool_samples(features))
        if observation_noise:
            std = np.sqrt(std**2 + self.noise_std**2)
        return {"mean": mean.tolist(), "std": std.tolist()}

    # -- sampling -------------------------------------------------------------

    def pool_samples(self, smiles: Sequence[str]) -> np.ndarray:
        """Return ``[pool_passes, N]`` samples of ``y``, drawn once per SMILES and kept.

        Derived pass by pass from the kept pProp draws, so this is unchanged by the pProp
        caching: the mapping is applied to each pass, never to their mean.
        """
        return self._y_of(self.pool_samples_pprop(smiles))

    def pool_samples_pprop(self, smiles: Sequence[str]) -> np.ndarray:
        """Return ``[pool_passes, N]`` pProp samples, drawn once per SMILES and kept.

        These are the draws everything else about the pool is derived from: ``y`` per pass,
        the recorded mean and standard deviation, and a pProp-scale acquisition's score.
        A rejected SMILES is ``nan`` in every pass.
        """
        missing = list(dict.fromkeys(s for s in smiles if s not in self._pool_cache))
        if missing:
            drawn = self._sample_pprop_chunked(missing, self.pool_passes)
            for column, value in enumerate(missing):
                self._pool_cache[value] = drawn[:, column].copy()
        if not smiles:
            return np.empty((self.pool_passes, 0), dtype=np.float32)
        return np.stack([self._pool_cache[s] for s in smiles], axis=1)

    def save_pool_samples(
        self, candidates: Sequence[Candidate], round_index: int
    ) -> Path | None:
        """Write the ``[pool_passes, N]`` samples of a pool, columns in candidate order.

        These are the kept draws behind the pool's recorded mean and standard deviation, so
        any weight of the standard deviation can be recomputed later. Returns the path, or
        ``None`` when no ``pool_samples_path`` is set. An existing file is not overwritten.
        """
        if self.pool_samples_path is None:
            return None
        path = Path(self.pool_samples_path.format(round=f"{round_index:04d}"))
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite pool samples: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.pool_samples(self.encode_candidates(candidates)))
        _logger.info("Saved the pool's %d-pass samples to %s.", self.pool_passes, path)
        return path

    def save_pool_pprop_samples(
        self, candidates: Sequence[Candidate], round_index: int
    ) -> Path | None:
        """Write the ``[pool_passes, N]`` pProp samples of a pool, in candidate order.

        The pProp counterpart of :meth:`save_pool_samples`. These are the native draws, so a
        pProp-scale score can be recomputed exactly from them at any kappa, which the ``y``
        file does not allow above the mapping's turning point. ``None`` when no
        ``pprop_samples_path`` is set; an existing file is not overwritten.
        """
        if self.pprop_samples_path is None:
            return None
        path = Path(self.pprop_samples_path.format(round=f"{round_index:04d}"))
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite pProp samples: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.pool_samples_pprop(self.encode_candidates(candidates)))
        _logger.info("Saved the pool's %d-pass pProp samples to %s.", self.pool_passes, path)
        return path

    def predict_pprop_moments(self, smiles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and standard deviation of pProp over the kept ``pool_passes``."""
        return _moments(self.pool_samples_pprop(smiles))

    def sample_training(self, smiles: Sequence[str]) -> np.ndarray:
        """Return ``[train_passes, N]`` fresh samples of ``y``, not kept."""
        return self._y_of(self.sample_training_pprop(smiles))

    def sample_training_pprop(self, smiles: Sequence[str]) -> np.ndarray:
        """Return ``[train_passes, N]`` fresh pProp samples, not kept. ``nan`` if rejected."""
        return self._sample_pprop_chunked(list(smiles), self.train_passes)

    def sample_pprop(self, smiles: Sequence[str], passes: int) -> np.ndarray:
        """Return ``[passes, N]`` pProp samples. Every SMILES must featurize."""
        self._load()
        graphs = self._featurize(list(smiles))
        if any(graph is None for graph in graphs):
            raise ValueError("Some SMILES could not be featurized.")
        return self._to_pprop(self._forward_passes(graphs, passes))

    def predict_pprop_without_dropout(self, smiles: Sequence[str]) -> np.ndarray:
        """Return one deterministic pProp per SMILES. For checks against training only."""
        self._load()
        graphs = self._featurize(list(smiles))
        self._model.eval()
        try:
            with torch.no_grad(), torch.autocast(self._device_type(), enabled=False):
                outputs = [
                    self._model(self._trunk_module.collate(graphs[i : i + self.batch_size]))
                    .float()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                    for i in range(0, len(graphs), self.batch_size)
                ]
        finally:
            self._enable_dropout()
        return self._to_pprop(np.concatenate(outputs))

    def y_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the tabulated ``pProp -> y`` mapping, building it on first use."""
        if self._y_table is None:
            model = HitRateModel.from_files(
                self.hitrate_params, self.score_pprop_table, self.hitrate_target
            )
            self._y_table = pprop_to_y_table(model, self.pki_threshold)
        return self._y_table

    def to_y(self, pprop: np.ndarray) -> np.ndarray:
        """Map pProp to ``y``, element by element, in the per-pass float32 of the passes."""
        return np.interp(pprop, *self.y_table()).astype(np.float32)

    def to_y_double(self, pprop: np.ndarray) -> np.ndarray:
        """Map pProp to ``y`` without downcasting; for scores derived from the moments."""
        return np.interp(pprop, *self.y_table())

    def peak_pprop(self) -> float:
        """Return the pProp at which the ``pProp -> y`` mapping is largest."""
        grid, table = self.y_table()
        return float(grid[np.argmax(table)])

    # -- internals ------------------------------------------------------------

    def _y_of(self, pprop: np.ndarray) -> np.ndarray:
        """Map pProp passes to ``y``, giving a rejected molecule ``y = 0`` as before."""
        rejected = np.isnan(pprop)
        out = self.to_y(np.where(rejected, 0.0, pprop))
        out[rejected] = 0.0
        return out

    def _sample_pprop_chunked(self, smiles: list[str], passes: int) -> np.ndarray:
        """``[passes, N]`` pProp draws, featurizing in chunks. ``nan`` where rejected."""
        self._load()
        out = np.full((passes, len(smiles)), np.nan, dtype=np.float32)
        if not smiles:
            return out
        started = time.perf_counter()
        for lo in range(0, len(smiles), _FEATURIZE_CHUNK):
            graphs = self._featurize(smiles[lo : lo + _FEATURIZE_CHUNK])
            good = [index for index, graph in enumerate(graphs) if graph is not None]
            if good:
                samples = self._forward_passes([graphs[i] for i in good], passes)
                out[:, [lo + i for i in good]] = self._to_pprop(samples)
            if len(smiles) > _FEATURIZE_CHUNK:
                done = lo + len(graphs)
                _logger.info(
                    "MiniMol scoring: %d/%d molecules, %d passes, %.0f molecules/s.",
                    done, len(smiles), passes, done / (time.perf_counter() - started),
                )
        return out

    def _forward_passes(self, graphs: list[Any], passes: int) -> np.ndarray:
        """``[passes, N]`` normalized network outputs with dropout on."""
        out = np.empty((passes, len(graphs)), dtype=np.float32)
        with torch.no_grad(), torch.autocast(self._device_type(), enabled=False):
            for start in range(0, len(graphs), self.batch_size):
                chunk = graphs[start : start + self.batch_size]
                base = self._trunk_module.collate(chunk * self.copies)
                for first in range(0, passes, self.copies):
                    # forward() overwrites the batch's features, hence the clone.
                    batch = {
                        "features": base["features"].clone(),
                        "batch_indices": base["batch_indices"],
                    }
                    values = self._model(batch).float().cpu().numpy()
                    out[first : first + self.copies, start : start + len(chunk)] = (
                        values.reshape(self.copies, len(chunk))
                    )
        if not np.isfinite(out).all():
            raise ValueError("The MiniMol surrogate returned non-finite values.")
        return out

    def _featurize(self, smiles: list[str]) -> list[Any]:
        """One graph per SMILES, or ``None`` for one the featurizer rejects."""
        with _graphium_float32_compatibility():
            try:
                return list(self._trunk_module.featurize_raw(smiles))
            except ValueError:
                graphs: list[Any] = []
                for value in smiles:
                    try:
                        graphs.append(self._trunk_module.featurize_raw([value])[0])
                    except ValueError:
                        graphs.append(None)
                        self.unfeaturized.add(value)
                        _logger.warning(
                            "Could not featurize %r; it is given y = 0 (%d so far).",
                            value,
                            len(self.unfeaturized),
                        )
                return graphs

    def _to_pprop(self, normalized: np.ndarray) -> np.ndarray:
        return normalized * self._stats["std"] + self._stats["mean"]

    def _device_type(self) -> str:
        return next(self._model.parameters()).device.type

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.state_path.is_file():
            raise FileNotFoundError(f"MiniMol checkpoint not found: {self.state_path}")
        with _temporary_sys_path(self.package_path):
            trunk_module, head_module, model_module = (
                importlib.import_module(f"minimol_ampc.{name}")
                for name in ("trunk", "head", "model")
            )
        checkpoint = torch.load(self.state_path, map_location="cpu", weights_only=False)
        settings, stats = checkpoint["args"], checkpoint["norm_stats"]
        if stats["strategy"] != "zscore":
            raise ValueError(f"Expected a z-scored target, got {stats['strategy']!r}.")
        device = torch.device(self.device)
        # Building graphium's predictor reseeds torch and numpy globally, and building the head
        # draws initial weights. Put the caller's generators back, so loading the surrogate
        # does not decide or shift the run's later draws.
        with _preserved_random_state():
            with _graphium_float32_compatibility():
                trunk = trunk_module.MiniMolTrunk(
                    accelerator="gpu" if device.type == "cuda" else "cpu"
                )
            trunk.datamodule.smiles_transformer = functools.partial(
                _minimol_molecule_transform, **trunk.datamodule.featurization
            )
            changed = 0
            for scope in _TRUNK_DROPOUT_SCOPES:
                for module in getattr(trunk, scope).modules():
                    if isinstance(module, nn.Dropout):
                        module.p = float(settings["trunk_dropout"])
                        changed += 1
            if not changed:
                raise ValueError("No trunk dropout module was found; the rate was not applied.")
            head = head_module.MLPHead(
                in_dim=512,
                hidden_dims=(settings["hidden_dim"],) * settings["head_layers"],
                out_dim=1,
                activation=settings["head_activation"],
                dropout=settings["head_dropout"],
                norm=None if settings["head_norm"] == "none" else settings["head_norm"],
            )
            model = model_module.MiniMolRegressor(trunk, head)
            model.load_state_dict(checkpoint["model"], strict=True)
        self._model = model.to(device)
        self._trunk_module = trunk
        self._stats = stats
        self.checkpoint_sha256 = hashlib.sha256(self.state_path.read_bytes()).hexdigest()
        self._pool_cache.clear()
        self._enable_dropout()
        _logger.info(
            "MiniMol restored from %s (sha256 %s): trunk dropout %s on %d "
            "module(s), head dropout %s, %d dropout module(s) live.",
            self.state_path,
            self.checkpoint_sha256[:12],
            settings["trunk_dropout"],
            changed,
            settings["head_dropout"],
            self.live_dropout_modules,
        )

    def _enable_dropout(self) -> None:
        """Evaluation mode, except the dropout modules, which stay stochastic."""
        self._model.eval()
        live = [m for m in self._model.modules() if isinstance(m, nn.Dropout)]
        if not live:
            raise ValueError("The model has no dropout module, so every pass would be equal.")
        for module in live:
            module.train()
        self.live_dropout_modules = len(live)


class DeterministicMiniMolSurrogate(MCDropoutMiniMolSurrogate):
    """Restored MiniMol regressor scored with one forward pass, dropout off.

    The same checkpoint, featurization, pProp-to-``y`` mapping and saved files as the parent,
    with a single pass in place of many: every sample array is ``[1, N]``, the latent standard
    deviation is exactly ``0`` and scoring a molecule twice gives the same number up to
    floating-point error. Reading the training reward and the pool from the same method keeps
    the two consistent.

    Parameters are those of :class:`MCDropoutMiniMolSurrogate` without the pass counts.
    """

    _min_passes = 1

    def __init__(self, *, batch_size: int = 512, **kwargs: Any) -> None:
        fixed = {"train_passes", "pool_passes", "copies"} & kwargs.keys()
        if fixed:
            raise TypeError(f"A deterministic surrogate has no {', '.join(sorted(fixed))}.")
        super().__init__(
            train_passes=1, pool_passes=1, copies=1, batch_size=batch_size, **kwargs
        )

    def _enable_dropout(self) -> None:
        """Evaluation mode throughout: no dropout module stays stochastic."""
        self._model.eval()
        live = sum(m.training for m in self._model.modules() if isinstance(m, nn.Dropout))
        if live:
            raise RuntimeError(f"{live} dropout module(s) are still in training mode.")
        self.live_dropout_modules = 0


@contextlib.contextmanager
def _preserved_random_state() -> Iterator[None]:
    """Restore the numpy, torch CPU and CUDA generator states on exit."""
    numpy_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            np.random.set_state(numpy_state)


def _moments(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation over the passes, in double precision."""
    values = samples.astype(np.float64)
    return values.mean(axis=0), values.std(axis=0)
