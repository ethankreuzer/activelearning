"""Tests for keeping the docked poses DOCK3 writes."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from activelearning.applications.molecules.dock3_oracle import (
    _build_indock,
    _read_pose_file,
)
from activelearning.monitoring.run_writer import JSONLinesRunWriter
from activelearning.utils.types import DockingPose


def _patched_indock(tmp_path: Path, **kwargs) -> str:
    template = tmp_path / "INDOCK"
    template.write_text(
        "DOCK 3.7 parameter\n"
        "mol2_score_maximum            -80.00\n"
        "bump_maximum                  10.0\n"
        "split_database_index\n"
    )
    return _build_indock(template, tmp_path / "lig.db2", tmp_path, **kwargs).read_text()


def test_save_all_poses_raises_only_the_mol2_cutoff(tmp_path: Path) -> None:
    text = _patched_indock(tmp_path, save_all_poses=True)

    assert "mol2_score_maximum            1.0e10\n" in text
    assert "bump_maximum                  10.0\n" in text


def test_cutoff_is_unchanged_when_not_saving(tmp_path: Path) -> None:
    assert "-80.00" in _patched_indock(tmp_path)


def test_read_pose_file_decompresses_gzip(tmp_path: Path) -> None:
    (tmp_path / "test.mol2.gz").write_bytes(gzip.compress(b"pose\n"))

    assert _read_pose_file(tmp_path) == "pose\n"


@pytest.mark.parametrize("content", [None, b"", b"not gzip"])
def test_read_pose_file_returns_none_without_a_usable_pose(
    tmp_path: Path, content: bytes | None
) -> None:
    if content is not None:
        (tmp_path / "test.mol2.gz").write_bytes(content)

    assert _read_pose_file(tmp_path) is None


def test_run_writer_labels_each_pose(tmp_path: Path) -> None:
    writer = JSONLinesRunWriter(tmp_path)

    writer.record_poses(
        3,
        [
            DockingPose("CCO", 1, -70.0, "first pose\n"),
            DockingPose("CCN", 1, -90.5, "second pose"),
        ],
    )

    path = tmp_path / "artifacts/oracle/general/round_0003/docked_poses.mol2.gz"
    with gzip.open(path, "rt") as handle:
        assert handle.read() == (
            "########## AL_SMILES: CCO\n"
            "########## AL_FIDELITY: 1\n"
            "########## AL_RAW_SCORE: -70.0\n"
            "first pose\n"
            "########## AL_SMILES: CCN\n"
            "########## AL_FIDELITY: 1\n"
            "########## AL_RAW_SCORE: -90.5\n"
            "second pose\n"
        )


def test_run_writer_writes_nothing_without_poses(tmp_path: Path) -> None:
    JSONLinesRunWriter(tmp_path).record_poses(1, [])

    assert not (tmp_path / "artifacts").exists()
