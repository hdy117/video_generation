"""Tests for the memmap clip writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from videogen.data.writer import MemmapClipWriter


def clip(value: int) -> np.ndarray:
    return np.full((4, 8, 8, 3), value, dtype=np.uint8)


def test_writes_all_clips_and_renames(tmp_path: Path) -> None:
    path = tmp_path / "train.npy"
    writer = MemmapClipWriter(path, capacity=2, clip_shape=(4, 8, 8, 3))
    writer.open()
    writer.append(clip(1))
    writer.append(clip(2))

    written = writer.finalize()

    assert written == 2
    assert path.exists()
    assert not (tmp_path / "train.tmp.npy").exists()
    array = np.load(path, mmap_mode="r")
    assert array.shape == (2, 4, 8, 8, 3)
    assert array.dtype == np.uint8
    assert array[0, 0, 0, 0, 0] == 1
    assert array[1, 0, 0, 0, 0] == 2


def test_compacts_when_fewer_clips_were_written(tmp_path: Path) -> None:
    path = tmp_path / "test.npy"
    writer = MemmapClipWriter(path, capacity=4, clip_shape=(4, 8, 8, 3))
    writer.open()
    writer.append(clip(7))
    writer.append(clip(8))

    written = writer.finalize()

    assert written == 2
    array = np.load(path, mmap_mode="r")
    assert array.shape == (2, 4, 8, 8, 3)
    assert np.all(array[:] == np.array([7, 8])[:, None, None, None, None])


def test_append_rejects_wrong_shape(tmp_path: Path) -> None:
    writer = MemmapClipWriter(tmp_path / "x.npy", capacity=1, clip_shape=(4, 8, 8, 3))
    writer.open()

    with pytest.raises(ValueError, match="shape"):
        writer.append(np.zeros((4, 8, 8), dtype=np.uint8))


def test_append_beyond_capacity_is_rejected(tmp_path: Path) -> None:
    writer = MemmapClipWriter(tmp_path / "x.npy", capacity=1, clip_shape=(4, 8, 8, 3))
    writer.open()
    writer.append(clip(1))

    with pytest.raises(RuntimeError, match="capacity"):
        writer.append(clip(2))
