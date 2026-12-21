"""Tests for the generic memmap array writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from videogen.utils.memmap_writer import MemmapArrayWriter


def test_writes_float16_items_and_compacts(tmp_path: Path) -> None:
    path = tmp_path / "latent.npy"
    writer = MemmapArrayWriter(path, capacity=4, item_shape=(2, 3), dtype=np.float16)
    writer.open()
    writer.append(np.full((2, 3), 1.5, dtype=np.float16))
    writer.append(np.full((2, 3), 2.25, dtype=np.float16))

    written = writer.finalize()

    assert written == 2
    assert not (tmp_path / "latent.tmp.npy").exists()
    array = np.load(path, mmap_mode="r")
    assert array.shape == (2, 2, 3)
    assert array.dtype == np.float16
    assert array[0, 0, 0] == np.float16(1.5)
    assert array[1, 0, 0] == np.float16(2.25)


def test_writes_uint8_items(tmp_path: Path) -> None:
    path = tmp_path / "mask.npy"
    writer = MemmapArrayWriter(path, capacity=1, item_shape=(4,), dtype=np.uint8)
    writer.open()
    writer.append(np.asarray([1, 0, 1, 0], dtype=np.uint8))

    assert writer.finalize() == 1
    array = np.load(path)
    assert array.dtype == np.uint8
    assert array.tolist() == [[1, 0, 1, 0]]


def test_rejects_wrong_shape(tmp_path: Path) -> None:
    writer = MemmapArrayWriter(
        tmp_path / "x.npy", capacity=1, item_shape=(2, 3), dtype=np.float16
    )
    writer.open()

    with pytest.raises(ValueError, match="shape"):
        writer.append(np.zeros((2, 4), dtype=np.float16))


def test_rejects_wrong_dtype(tmp_path: Path) -> None:
    writer = MemmapArrayWriter(
        tmp_path / "x.npy", capacity=1, item_shape=(2, 3), dtype=np.float16
    )
    writer.open()

    with pytest.raises(ValueError, match="dtype"):
        writer.append(np.zeros((2, 3), dtype=np.float32))


def test_rejects_append_beyond_capacity(tmp_path: Path) -> None:
    writer = MemmapArrayWriter(
        tmp_path / "x.npy", capacity=1, item_shape=(2,), dtype=np.float16
    )
    writer.open()
    writer.append(np.zeros((2,), dtype=np.float16))

    with pytest.raises(RuntimeError, match="capacity"):
        writer.append(np.zeros((2,), dtype=np.float16))


def test_rejects_append_before_open(tmp_path: Path) -> None:
    writer = MemmapArrayWriter(
        tmp_path / "x.npy", capacity=1, item_shape=(2,), dtype=np.float16
    )

    with pytest.raises(RuntimeError, match="not open"):
        writer.append(np.zeros((2,), dtype=np.float16))
