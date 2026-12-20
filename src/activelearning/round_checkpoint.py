"""Continue an interrupted active-learning run from where it stopped.

With a ``checkpoint`` block in the config, the loop saves under ``checkpoint.dir``::

    run.json                  which configuration the directory belongs to
    round_0001/proposal.pkl   the generated pool and the selected molecules, before docking
    round_0001/oracle_000.pkl the oracle's answers, one file per ``oracle_chunk_size`` molecules
    round_0001/finished.pkl   the round's observations and cost, once it is fully recorded

Starting the same command again replays the finished rounds into the dataset, the budget and the
list of attempted molecules, then continues the round that was cut short: a saved proposal is not
generated again, and answered molecules are not queried again. A surrogate that writes its own fit
to disk (:class:`~activelearning.applications.molecules.refit_minimol_surrogate.RefitMiniMolSurrogate`)
finds it there. What is repeated is the step that was running: a fit, a policy training or one
oracle chunk.

Every file is written under a temporary name and renamed, so a file that exists is complete.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from activelearning.oracle.oracle import Oracle
from activelearning.utils.types import Candidate, Observation

__all__ = ["FinishedRound", "Proposal", "RoundCheckpoint", "RoundCheckpointConfig"]

_logger = logging.getLogger(__name__)

#: Sections that may differ when a run is continued: how far it goes and how it is reported.
_FREE_SECTIONS = ("budget", "logger", "run_writer", "diagnostics", "checkpoint")


@dataclass(frozen=True)
class Proposal:
    """What a round decided before it queried the oracle."""

    #: The pool as sampled, before any pool filter.
    proposed: Sequence[Candidate]
    selected: Sequence[Candidate]
    selection_scores: Any
    num_already_queried: int | None
    sampler_state: Mapping[str, Any]


@dataclass(frozen=True)
class FinishedRound:
    """What a completed round leaves to the rounds after it."""

    selected: Sequence[Candidate]
    #: The usable observations, as they were added to the dataset.
    observations: Sequence[Observation]
    cost: float
    sampler_state: Mapping[str, Any]
    prequential_history: tuple[Any, ...]


class RoundCheckpoint:
    """Reads and writes one run's checkpoint directory."""

    def __init__(
        self,
        directory: Path,
        oracle_chunk_size: int | None = None,
        max_rounds_per_run: int | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.oracle_chunk_size = oracle_chunk_size
        self.max_rounds_per_run = max_rounds_per_run

    def claim(self, config: Mapping[str, Any]) -> None:
        """Tie the directory to ``config``, or check that it already belongs to it.

        Raises
        ------
        ValueError
            If the directory was written by a run configured differently. The budget, logger,
            run-writer, diagnostics and checkpoint sections are free to change.
        """
        relevant = {k: v for k, v in config.items() if k not in _FREE_SECTIONS}
        sections = {
            name: hashlib.sha256(
                json.dumps(value, sort_keys=True, default=str).encode()
            ).hexdigest()
            for name, value in relevant.items()
        }
        path = self.directory / "run.json"
        if path.exists():
            saved = json.loads(path.read_text())["sections"]
            changed = sorted(
                name for name in saved.keys() | sections.keys()
                if saved.get(name) != sections.get(name)
            )
            if changed:
                raise ValueError(
                    f"{self.directory} belongs to a run with other settings in: "
                    f"{', '.join(changed)}. Continue it with the settings it started with, or "
                    "use another run name."
                )
            return
        self._write(path, json.dumps({"sections": sections}, indent=2).encode())

    def finished_rounds(self) -> list[FinishedRound]:
        """Return the completed rounds, in order from the first."""
        rounds = []
        while (path := self._round(len(rounds) + 1) / "finished.pkl").exists():
            rounds.append(self._load(path))
        return rounds

    def load_proposal(self, round_index: int) -> Proposal | None:
        """Return the round's saved proposal, or ``None`` if it had not got that far."""
        path = self._round(round_index) / "proposal.pkl"
        return self._load(path) if path.exists() else None

    def save_proposal(self, round_index: int, proposal: Proposal) -> None:
        """Save what the round is about to query."""
        self._dump(self._round(round_index) / "proposal.pkl", proposal)

    def query(
        self, oracle: Oracle, round_index: int, selected: Sequence[Candidate]
    ) -> list[Observation]:
        """Query the oracle chunk by chunk, reading back the chunks already answered."""
        size = self.oracle_chunk_size or max(1, len(selected))
        observations: list[Observation] = []
        for number, start in enumerate(range(0, len(selected), size)):
            chunk = list(selected[start : start + size])
            path = self._round(round_index) / f"oracle_{number:03d}.pkl"
            if path.exists():
                saved_for, answers = self._load(path)
                if [(c.x, c.fidelity) for c in chunk] != saved_for:
                    raise ValueError(
                        f"{path} answers other molecules than this round selected. Was "
                        "checkpoint.oracle_chunk_size changed in the middle of the round?"
                    )
                _logger.info("Round %d: reusing %s.", round_index, path)
            else:
                answers = list(oracle.query(chunk))
                self._dump(path, ([(c.x, c.fidelity) for c in chunk], answers))
            observations.extend(answers)
        return observations

    def finish_round(self, round_index: int, finished: FinishedRound) -> None:
        """Mark the round complete. Everything else it wrote must already be on disk."""
        self._dump(self._round(round_index) / "finished.pkl", finished)

    def _round(self, round_index: int) -> Path:
        return self.directory / f"round_{round_index:04d}"

    def _dump(self, path: Path, value: Any) -> None:
        self._write(path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))

    @staticmethod
    def _load(path: Path) -> Any:
        with path.open("rb") as handle:
            return pickle.load(handle)

    @staticmethod
    def _write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)


class RoundCheckpointConfig(BaseModel):
    """Configuration for continuing an interrupted run.

    Parameters
    ----------
    dir : Path
        The run's own checkpoint directory. If it holds finished rounds, the run continues them.
    oracle_chunk_size : int, optional
        Save the oracle's answers every this many molecules. ``None`` saves a round's answers
        together, so a round cut short while querying repeats all of it.
    max_rounds_per_run : int, optional
        Stop after this many rounds finished by *this* process, counting from where the run was
        continued, and leave the rest to the next start. ``1`` makes one Slurm job one round. The
        run's own round count (``budget.max_rounds``) is unchanged, so every start can carry the
        same full command. This section is free to change between starts, so it may differ
        between the jobs of one run.
    """

    model_config = {"extra": "forbid"}

    dir: Path
    oracle_chunk_size: int | None = Field(default=None, ge=1)
    max_rounds_per_run: int | None = Field(default=None, ge=1)

    def build(self) -> RoundCheckpoint:
        """Build the checkpoint; nothing is written until the run starts."""
        return RoundCheckpoint(self.dir, self.oracle_chunk_size, self.max_rounds_per_run)
