"""Exact fixed-feature GP fitted on a fixed-size subset of the archive.

The active-learning loop hands :meth:`fit` every labeled observation -- the
archive, which starts at the 10M initial set and grows by each round's
acquisitions. An exact GP cannot fit that, so
:class:`SubsetFixedFeatureGPSurrogate` asks a :class:`TrainingSubsetSelector`
for a training set of bounded size and fits :class:`FixedFeatureGPSurrogate` on
that alone. The loop, the dataset and the acquisition still see the full
archive.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import numpy as np
import torch
from matplotlib.figure import Figure

from activelearning.surrogate.encoder import FixedEncoder
from activelearning.surrogate.fixed_feature_gp import FixedFeatureGPSurrogate
from activelearning.surrogate.training_subset import (
    TrainingSubset,
    TrainingSubsetSelector,
)
from activelearning.utils.types import DEFAULT_FIDELITY, Observation

_logger = logging.getLogger(__name__)

#: Name of the per-fit training-set CSV, formatted with the fit index.
SUBSET_FILE_TEMPLATE = "training_subset_fit_{index:04d}.csv"

#: Name of the per-fit GP state file, formatted with the fit index. Written
#: beside the subset CSV of the SAME index, because an exact GP's state dict
#: carries hyperparameters and transforms but not the data it conditions on:
#: with the features below, these reconstruct a round's surrogate. See
#: :func:`load_fit`.
STATE_FILE_TEMPLATE = "gp_state_fit_{index:04d}.pt"

#: Name of the per-fit training-feature matrix, formatted with the fit index:
#: the model inputs the fit was built on, row for row with the subset CSV of the
#: same index. Saved rather than re-encoded because molecules outside the
#: feature store are encoded live and not kept, and encoding them again need not
#: return the same numbers (job 24138828 compared two clusters).
FEATURES_FILE_TEMPLATE = "training_features_fit_{index:04d}.npy"


def read_training_subset(path: Path) -> list[Observation]:
    """Read a per-fit training-set CSV back into observations.

    The rows a fit trained on, in the order it trained on them, which is the
    order an exact GP's state dict assumes. ``archive_index`` is dropped: it
    locates the row in the archive of that round, which a later archive no
    longer indexes the same way.

    Parameters
    ----------
    path : Path
        A ``training_subset_fit_<k>.csv`` written by
        :class:`SubsetFixedFeatureGPSurrogate`.

    Returns
    -------
    list[Observation]
        The training set, ready to pass to
        :meth:`FixedFeatureGPSurrogate.restore`.

    Raises
    ------
    ValueError
        If the file has no rows, since a restore needs its training data.
    """
    observations: list[Observation] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fidelity = row["fidelity"]
            observations.append(
                Observation(
                    x=row["x"],
                    y=float(row["y"]),
                    # Blank is how _write_subset records a None fidelity, so it
                    # reads back as the default rather than as a guess: a
                    # substituted fidelity would restore the fit at the wrong
                    # one and nothing downstream would complain.
                    fidelity=(
                        DEFAULT_FIDELITY if fidelity == "" else int(fidelity)
                    ),
                )
            )
    if not observations:
        raise ValueError(f"{path} holds no training rows to restore from.")
    return observations


def load_fit(
    directory: Path,
    index: int,
    surrogate: FixedFeatureGPSurrogate,
    *,
    allow_reencoding: bool = False,
) -> FixedFeatureGPSurrogate:
    """Restore the exact GP of one fit into ``surrogate``.

    Reads what this module writes -- the training-set CSV, the state dict and
    the training features of the same index -- and rebuilds the fitted model on
    them instead of refitting or encoding. ``surrogate`` must be built with the
    SAME configuration the run used (encoder, kernel, ard, outputscale,
    prior_mean, the transforms), or loading the state raises: the state dict is
    keyed to the model structure, not to a description of it. The run's
    ``effective.surrogate`` config and the encoder checkpoint recorded in
    ``provenance.input_files`` are what makes that reconstructable after the
    fact. Bind the run's runtime too: an unbound surrogate computes on the CPU
    in float64, which is not what a float32 round predicted.

    Only the training features are saved. Molecules predicted afterwards are
    encoded by ``surrogate``'s encoder as usual.

    Conditioning on the training set is the fit's cost, not a lookup: this
    needs the same class of GPU the round ran on.

    Parameters
    ----------
    directory : Path
        The run's ``training_subsets`` directory.
    index : int
        Zero-based fit index. Fit ``k`` is the surrogate of the run's
        ``round_{k+1}`` artifacts.
    surrogate : FixedFeatureGPSurrogate
        An unfitted surrogate of the run's configuration, restored in place.
    allow_reencoding : bool, default=False
        Encode the training molecules again when the fit has no saved features,
        as in runs from before they were saved. The restored GP then matches
        the fit only if the encoder returns the same features.

    Returns
    -------
    FixedFeatureGPSurrogate
        ``surrogate``, restored and in eval mode.

    Raises
    ------
    FileNotFoundError
        If the training CSV or the state is missing, or the features are and
        ``allow_reencoding`` is false.
    """
    directory = Path(directory)
    subset_path = directory / SUBSET_FILE_TEMPLATE.format(index=index)
    state_path = directory / STATE_FILE_TEMPLATE.format(index=index)
    features_path = directory / FEATURES_FILE_TEMPLATE.format(index=index)
    for path in (subset_path, state_path):
        if not path.is_file():
            raise FileNotFoundError(f"No fit {index} in {directory}: {path} is absent.")
    train_features = None
    if features_path.is_file():
        train_features = torch.from_numpy(np.load(features_path))
    elif allow_reencoding:
        _logger.warning(
            "Fit %d has no saved training features; encoding them again, which "
            "need not reproduce the fit.",
            index,
        )
    else:
        raise FileNotFoundError(
            f"No saved features for fit {index}: {features_path} is absent. Pass "
            "allow_reencoding=True to encode the training molecules again."
        )
    surrogate.restore(
        read_training_subset(subset_path),
        torch.load(state_path, map_location="cpu", weights_only=True),
        train_features=train_features,
    )
    return surrogate


#: Target thresholds the chosen training set's composition is reported against.
#: The same ones the round's docked molecules are reported against, so the
#: archive enriching and the training set following it read on one scale.
_COMPOSITION_THRESHOLDS = (0.5, 0.4, 0.3, 0.2)


#: Bytes per GiB, so the metrics read on the scale an `nvidia-smi` total does.
_BYTES_PER_GIB = float(1 << 30)


def _cuda_available() -> bool:
    """Whether CUDA memory statistics can be read at all."""
    return torch.cuda.is_available()


def _cuda_reserved_gib() -> float | None:
    """Reserved CUDA memory right now, or ``None`` with no CUDA device."""
    if not _cuda_available():
        return None
    return torch.cuda.memory_reserved() / _BYTES_PER_GIB


def _reset_cuda_peak() -> None:
    """Start a fresh peak window, so the peak read after a fit is that fit's."""
    if _cuda_available():
        torch.cuda.reset_peak_memory_stats()


def _release_cached_cuda_blocks() -> None:
    """Return PyTorch's cached-but-unused CUDA blocks to the driver.

    The allocator does not hand freed blocks back on its own, so the previous
    round's fit stays *reserved* even though nothing holds it. That reserve is
    not reusable by the next fit's large contiguous allocations, and at this
    scale it is the difference between fitting and not: probe job 26162761
    entered round 2 with 48.63 GiB reserved against the 48.58 GiB round 1 had
    peaked at, i.e. essentially all of round 1's fit, none of it live. Round 2
    then had to find a second ~48 GiB beside it and peaked at 72.48 GiB of
    79.18. At 45,000 rows the same pattern ran out of device (job 26162757) and
    at 50,000 it ran out sooner (job 26159147), both with the OOM naming
    several GiB "reserved by PyTorch but unallocated".

    Called immediately before the fit rather than after it, because what
    matters is that the memory is free when the kernel matrix is allocated, and
    because the reading taken either side of this call is what separates the
    cached reserve from the genuinely resident policy, prior and encoder.

    The cost is that the fit re-acquires its blocks from the driver instead of
    reusing a warm pool: fractions of a second against a fit measured in
    minutes.
    """
    if _cuda_available():
        torch.cuda.empty_cache()


def _cuda_fit_memory_metrics(
    reserved_before_release: float | None,
    reserved_before_fit: float | None,
) -> dict[str, float]:
    """Report what the fit cost on the GPU, and what it had to share with.

    An exact GP's kernel matrix is ``n * n`` floats, so the fit is the loop's
    binding resource and it grows quadratically in the training-set size. The
    fit does not have the device to itself: the S3-GFN policy and prior, the
    encoder, and the previous round's acquisition state are all resident, and
    nothing releases the last of those before a refit. So a fit that succeeds
    in isolation can still fail in the loop, and the margin cannot be inferred
    from the training-set size alone.

    ``reserved_before_fit`` is therefore the important number, not the peak: it
    is everything resident that the fit did NOT allocate, which is the term a
    benchmark of the fit alone cannot see. Without it, a crash is the only
    evidence of how close a round came.

    The pair either side of :func:`_release_cached_cuda_blocks` separates two
    things a single reading conflates: ``released`` is allocator cache, which
    costs nothing to give back, while ``reserved_before_fit`` is the genuinely
    resident policy, prior, encoder and acquisition state, which does not go
    away and is what actually bounds the training-set size.

    Parameters
    ----------
    reserved_before_release : float or None
        Reserved GiB sampled before the cached blocks were released. ``None``
        skips every metric.
    reserved_before_fit : float or None
        Reserved GiB sampled after that release and immediately before the fit.

    Returns
    -------
    dict[str, float]
        What was resident before the fit, how much of it was merely cached, the
        fit's peak reserved, the device total and the headroom left at the
        peak. Empty with no CUDA device, so a CPU run and the tests record
        nothing rather than zeros that read as measurements.
    """
    if (
        reserved_before_release is None
        or reserved_before_fit is None
        or not _cuda_available()
    ):
        return {}
    peak = torch.cuda.max_memory_reserved() / _BYTES_PER_GIB
    total = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).total_memory / _BYTES_PER_GIB
    return {
        # What the fit had to share the device with, after the allocator's
        # cache was handed back: the live policy, prior, encoder and the
        # acquisition state the previous round left behind. This is the term
        # that bounds the training-set size.
        "profiling/surrogate/cuda_reserved_before_fit_gib": reserved_before_fit,
        # Allocator cache the previous round left reserved but unused, freed
        # before this fit. Large here means the release is doing the work.
        "profiling/surrogate/cuda_released_before_fit_gib": (
            reserved_before_release - reserved_before_fit
        ),
        "profiling/surrogate/cuda_peak_reserved_fit_gib": peak,
        "profiling/surrogate/cuda_total_gib": total,
        # How close this round came to the OOM. Falling toward zero over rounds
        # is the warning a crash would otherwise be the first sign of.
        "profiling/surrogate/cuda_headroom_at_peak_gib": total - peak,
    }


def _composition_metrics(
    *,
    archive_size: int,
    training: Sequence[Observation],
    top_count: int,
) -> dict[str, int | float]:
    """Summarize what the chosen training set is made of."""
    targets = [
        value
        for observation in training
        if (value := _finite_target(observation.y)) is not None
    ]
    metrics: dict[str, int | float] = {
        "surrogate/subset_gp/train/archive_size": archive_size,
        "surrogate/subset_gp/train/size": len(training),
        "surrogate/subset_gp/train/top_count": top_count,
        # How much of the archive the budget covered. 1.0 means the selection
        # was the identity and chose everything it was given.
        "surrogate/subset_gp/train/archive_fraction": (
            len(training) / archive_size if archive_size else 0.0
        ),
    }
    if not targets:
        return metrics
    for threshold in _COMPOSITION_THRESHOLDS:
        above = sum(target >= threshold for target in targets)
        metrics[f"surrogate/subset_gp/train/count_above_{threshold}"] = above
        metrics[f"surrogate/subset_gp/train/frac_above_{threshold}"] = above / len(
            targets
        )
    metrics["surrogate/subset_gp/train/y_mean"] = sum(targets) / len(targets)
    metrics["surrogate/subset_gp/train/y_max"] = max(targets)
    return metrics


def _band_metrics(diagnostics: Any) -> dict[str, int | float]:
    """Report each band's budget and size, where the selector banded the rows.

    The budget is what the selection gave the band and the size is what the
    band held, and the pair is what separates "the archive's mass moved up"
    from "the selector changed what it does". Empty for a selector without
    bands, or for a round whose archive fitted inside the budget and so was
    taken whole.
    """
    if not isinstance(diagnostics, dict):
        return {}
    bands = diagnostics.get("bands")
    if not isinstance(bands, list):
        return {}
    metrics: dict[str, int | float] = {}
    for band in bands:
        if not isinstance(band, dict) or "band" not in band:
            continue
        index = band["band"]
        budgets = band.get("budget_per_size")
        if isinstance(budgets, dict) and budgets:
            # One size is requested per round, so the single entry is it.
            budget = next(iter(budgets.values()))
            metrics[f"surrogate/subset_gp/band_{index}/budget"] = budget
        if "n_band" in band:
            metrics[f"surrogate/subset_gp/band_{index}/size"] = band["n_band"]
        if band.get("nn_ratio") is not None:
            # Above 1 the farthest-point pass spread the rows further apart
            # than an equal-sized random draw from the same band would.
            metrics[f"surrogate/subset_gp/band_{index}/nn_ratio"] = band["nn_ratio"]
    if diagnostics.get("n_kept") is not None:
        metrics["surrogate/subset_gp/train/kept_above_threshold"] = diagnostics[
            "n_kept"
        ]
    # The y cutoffs the bands were cut at. When the selector derived them from the
    # archive at the first subsetting round they exist nowhere else, and a rerun
    # or a resumed run needs them to pin. The two open ends are not finite and
    # are skipped; the index is the edge's position in the full list.
    edges = diagnostics.get("band_edges")
    if isinstance(edges, list):
        for index, edge in enumerate(edges):
            if isinstance(edge, (int, float)) and math.isfinite(edge):
                metrics[f"surrogate/subset_gp/band_edge_{index}"] = float(edge)
    return metrics


def _finite_target(value: Any) -> float | None:
    """Return a finite scalar target, or ``None`` when it is not one."""
    try:
        target = float(value)
    except (TypeError, ValueError):
        return None
    return target if math.isfinite(target) else None


class SubsetFixedFeatureGPSurrogate(FixedFeatureGPSurrogate):
    """:class:`FixedFeatureGPSurrogate` fitted on a selected subset each round."""

    def __init__(
        self,
        encoder: FixedEncoder,
        *,
        selector: TrainingSubsetSelector,
        subset_dir: Optional[Path] = None,
        ard: bool = True,
        kernel: Literal["rbf", "matern"] = "rbf",
        lengthscale_prior: bool = True,
        outputscale: bool = False,
        constant_kernel: bool = False,
        prior_mean: Optional[float] = None,
        noise_std_floor: Optional[float] = None,
        scale_inputs: bool = True,
        standardize_outputs: bool = True,
        fit_kwargs: Optional[dict[str, Any]] = None,
        max_cholesky_size: Optional[int] = None,
        accept_abnormal_lbfgsb: bool = False,
        is_multi_fidelity: bool = False,
    ) -> None:
        """Initialize the subset GP.

        Parameters
        ----------
        encoder : FixedEncoder
            Non-trainable mapping from raw domain values to features.
        selector : TrainingSubsetSelector
            Chooses the rows of the archive each fit trains on.
        subset_dir : Path, optional
            Directory that receives, per fit, one
            ``training_subset_fit_<k>.csv`` listing the chosen rows, one
            ``gp_state_fit_<k>.pt`` holding the fitted GP state and one
            ``training_features_fit_<k>.npy`` holding the rows' features.
            ``None`` writes none of them. They are written together
            deliberately: an exact GP's state dict does not carry the data it
            conditions on, so one setting governs all three, paired by index.
            :func:`load_fit` reads a round back.
        ard, kernel, lengthscale_prior, outputscale, constant_kernel,
        prior_mean, noise_std_floor, scale_inputs, standardize_outputs,
        fit_kwargs, max_cholesky_size, accept_abnormal_lbfgsb, is_multi_fidelity
            As for :class:`FixedFeatureGPSurrogate`. A saved ``state_path`` is
            not supported: it assumes the exact training set it was fitted on.
        """
        super().__init__(
            encoder,
            ard=ard,
            kernel=kernel,
            lengthscale_prior=lengthscale_prior,
            outputscale=outputscale,
            constant_kernel=constant_kernel,
            prior_mean=prior_mean,
            noise_std_floor=noise_std_floor,
            scale_inputs=scale_inputs,
            standardize_outputs=standardize_outputs,
            fit_kwargs=fit_kwargs,
            max_cholesky_size=max_cholesky_size,
            accept_abnormal_lbfgsb=accept_abnormal_lbfgsb,
            is_multi_fidelity=is_multi_fidelity,
        )
        self._selector = selector
        self._subset_dir = None if subset_dir is None else Path(subset_dir)
        self._fit_count = 0
        self._fit_profiling: dict[str, float] = {}
        self._last_composition: dict[str, int | float] = {}
        self.last_subset: TrainingSubset | None = None

    def get_resolved_settings(self) -> dict[str, Any]:
        """Add the training-subset selector to the GP's settings."""
        settings = super().get_resolved_settings()
        if not settings:
            return {}
        return settings | {"training_subset": self._selector.get_resolved_settings()}

    def fit(self, observations: Iterable[Observation]) -> None:
        """Select the training rows from the archive and fit on them alone.

        Records the fit's CUDA memory alongside its timings, because the exact
        GP's kernel matrix is the loop's binding resource and the only evidence
        otherwise is a crash. See :func:`_cuda_fit_memory_metrics` for what the
        numbers mean and why the pre-fit reading is the important one.

        Parameters
        ----------
        observations : Iterable[Observation]
            The full archive. An empty iterable leaves the surrogate unchanged.
        """
        archive = list(observations)
        if not archive:
            return
        started = time.perf_counter()
        subset = self._selector.select(archive, encoder=self._encoder)
        selected_s = time.perf_counter() - started
        training = [archive[index] for index in subset.indices]
        fit_index = self._fit_count
        if self._subset_dir is not None:
            self._write_subset(archive, subset)
        self._fit_count += 1
        self.last_subset = subset
        self._last_composition = _composition_metrics(
            archive_size=len(archive), training=training, top_count=subset.top_count
        )
        self._last_composition.update(
            _band_metrics(getattr(self._selector, "last_diagnostics", {}))
        )

        # Hand back the previous round's cached blocks before allocating this
        # round's kernel matrix; see _release_cached_cuda_blocks for why that is
        # the difference between fitting and not at this scale.
        reserved_before_release = _cuda_reserved_gib()
        _release_cached_cuda_blocks()
        reserved_before_fit = _cuda_reserved_gib()
        _reset_cuda_peak()
        started = time.perf_counter()
        super().fit(training)
        if self._subset_dir is not None:
            self._write_state(fit_index)
        self._fit_profiling = {
            "profiling/surrogate/subset_select_s": selected_s,
            "profiling/surrogate/gp_fit_s": time.perf_counter() - started,
            "profiling/surrogate/archive_size": float(len(archive)),
            "profiling/surrogate/subset_size": float(len(training)),
            "profiling/surrogate/subset_top_count": float(subset.top_count),
            **_cuda_fit_memory_metrics(
                reserved_before_release, reserved_before_fit
            ),
        }
        # After the timings, so gp_fit_s does not take in tens of MB of disk.
        if self._subset_dir is not None:
            self._write_features(fit_index)

    def drain_round_diagnostics(
        self,
        *,
        include_figures: bool,
        max_points: int,
    ) -> tuple[dict[str, int | float], dict[str, Figure]]:
        """Report the composition of the training set this round fitted on.

        What the GP was shown, beside what it learned from it: the archive it
        chose from, how much of it the budget covered, and how much of the
        chosen set sits above each target threshold. The fractions are the
        reading that matters over rounds -- as the archive enriches, the chosen
        set follows it, and the regime the GP is fitted in moves away from the
        one it was characterised in. ``top_count`` is the tail forced in
        outright, which the loop exists to grow.

        Returns
        -------
        tuple[dict[str, int | float], dict[str, Figure]]
            The composition metrics, and no figures. Empty before the first
            fit.
        """
        del include_figures
        composition = dict(self._last_composition)
        # The parent reports hyperparameters and never a figure, so the flag it
        # is given does not matter; max_points is passed through regardless.
        hyperparameters, figures = super().drain_round_diagnostics(
            include_figures=False, max_points=max_points
        )
        composition.update(hyperparameters)
        return composition, figures

    def update(self, observations: Iterable[Observation]) -> None:
        """Not supported: an incremental update would grow past the subset size.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            f"{type(self).__name__} refits on a new subset each round; call "
            "fit() with the full archive instead of update()."
        )

    def get_fit_profiling(self) -> dict[str, float]:
        """Return timings and sizes of the most recent fit."""
        return dict(self._fit_profiling)

    def _write_state(self, fit_index: int) -> None:
        """Record this fit's GP state beside the training set it was fitted on.

        Part of a recoverable round. The state dict holds the fitted
        hyperparameters and the input and outcome transforms -- kilobytes,
        against the hundreds of megabytes a round already writes. The data an
        exact GP conditions on, which the state dict does not carry, is in the
        CSV and the feature matrix of the same index. :func:`load_fit` reads
        all three.

        Tensors are moved to CPU so the file loads without the device it was
        fitted on, and a failure here is warned about rather than raised: a
        checkpoint that cannot be written must not end a run whose fit
        succeeded, and every metric and figure of that round is already safe.
        """
        assert self._subset_dir is not None
        state = self.get_state_dict()
        if state is None:
            # fit() is the only caller and it has just fitted, so this means
            # the model was not built -- worth a line rather than a silent skip.
            _logger.warning("No GP state to record for fit %d.", fit_index)
            return
        path = self._subset_dir / STATE_FILE_TEMPLATE.format(index=fit_index)
        try:
            self._subset_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {key: value.detach().cpu() for key, value in state.items()}, path
            )
        except Exception:
            _logger.warning("Could not record GP state to %s.", path, exc_info=True)

    def _write_features(self, fit_index: int) -> None:
        """Record the model inputs this fit was built on.

        The matrix itself, as the fit held it, row for row with the subset CSV
        of the same index. Written for every fit in full, so one fit reloads
        from its own three files without the feature store: 82 MB for 40,000
        rows of 512 float32 features. Written under a temporary name and then
        renamed, so a file that exists is complete. A failure is warned about
        rather than raised, as for the state.
        """
        assert self._subset_dir is not None
        path = self._subset_dir / FEATURES_FILE_TEMPLATE.format(index=fit_index)
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            train_X, _ = self.get_train_data()
            self._subset_dir.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as handle:
                np.save(handle, train_X.detach().cpu().numpy(), allow_pickle=False)
            os.replace(temporary, path)
        except Exception:
            _logger.warning(
                "Could not record training features to %s.", path, exc_info=True
            )
        finally:
            temporary.unlink(missing_ok=True)

    def _write_subset(
        self, archive: Sequence[Observation], subset: TrainingSubset
    ) -> None:
        """Record the chosen rows of this fit as a CSV."""
        assert self._subset_dir is not None
        self._subset_dir.mkdir(parents=True, exist_ok=True)
        # Features left here by an earlier run would pass for this fit's if its
        # own were never written.
        features = FEATURES_FILE_TEMPLATE.format(index=self._fit_count)
        (self._subset_dir / features).unlink(missing_ok=True)
        path = self._subset_dir / SUBSET_FILE_TEMPLATE.format(index=self._fit_count)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["archive_index", "x", "fidelity", "y"])
            for index in subset.indices:
                observation = archive[index]
                writer.writerow(
                    [
                        index,
                        observation.x,
                        "" if observation.fidelity is None else observation.fidelity,
                        observation.y,
                    ]
                )
