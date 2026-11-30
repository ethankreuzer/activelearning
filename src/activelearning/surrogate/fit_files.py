"""Per-fit files that let any round's GP be reloaded.

One fit writes three files under the same index: the training rows, the fitted
state and the training features. :func:`~activelearning.surrogate.subset_gp.load_fit`
reads them back. A write failure is warned about rather than raised: it must not
end a run whose fit succeeded.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from activelearning.utils.types import Observation

_logger = logging.getLogger(__name__)

#: Name of the per-fit training-set CSV, formatted with the fit index.
SUBSET_FILE_TEMPLATE = "training_subset_fit_{index:04d}.csv"

#: Name of the per-fit GP state file, formatted with the fit index. A state dict
#: does not carry the training data, so it is paired with the files below.
STATE_FILE_TEMPLATE = "gp_state_fit_{index:04d}.pt"

#: Name of the per-fit training-feature matrix, formatted with the fit index:
#: the model inputs the fit was built on, row for row with the CSV. Saved rather
#: than re-encoded because molecules outside the feature store are encoded live
#: and encoding them again need not return the same numbers.
FEATURES_FILE_TEMPLATE = "training_features_fit_{index:04d}.npy"


def write_rows(
    directory: Path,
    fit_index: int,
    archive: Sequence[Observation],
    indices: Sequence[int],
) -> None:
    """Record the rows a fit trains on, in training order."""
    directory.mkdir(parents=True, exist_ok=True)
    # Features left here by an earlier run would pass for this fit's if its own
    # were never written.
    (directory / FEATURES_FILE_TEMPLATE.format(index=fit_index)).unlink(
        missing_ok=True
    )
    path = directory / SUBSET_FILE_TEMPLATE.format(index=fit_index)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["archive_index", "x", "fidelity", "y"])
        for index in indices:
            observation = archive[index]
            writer.writerow(
                [
                    index,
                    observation.x,
                    "" if observation.fidelity is None else observation.fidelity,
                    observation.y,
                ]
            )


def write_state(
    directory: Path,
    fit_index: int,
    state: Mapping[str, torch.Tensor] | None,
) -> None:
    """Record a fit's state, moved to CPU so it loads without the fit's device."""
    if state is None:
        _logger.warning("No GP state to record for fit %d.", fit_index)
        return
    path = directory / STATE_FILE_TEMPLATE.format(index=fit_index)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({key: value.detach().cpu() for key, value in state.items()}, path)
    except Exception:
        _logger.warning("Could not record GP state to %s.", path, exc_info=True)


def write_features(
    directory: Path, fit_index: int, features: torch.Tensor | None
) -> None:
    """Record the unscaled model inputs of a fit.

    Written under a temporary name and then renamed, so a file that exists is
    complete.
    """
    path = directory / FEATURES_FILE_TEMPLATE.format(index=fit_index)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        if features is None:
            raise ValueError("the fit holds no training features")
        directory.mkdir(parents=True, exist_ok=True)
        with temporary.open("wb") as handle:
            np.save(handle, features.detach().cpu().numpy(), allow_pickle=False)
        os.replace(temporary, path)
    except Exception:
        _logger.warning(
            "Could not record training features to %s.", path, exc_info=True
        )
    finally:
        temporary.unlink(missing_ok=True)
