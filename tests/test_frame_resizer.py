"""Tests for fixed-size frame resizing."""

from __future__ import annotations

import numpy as np
import pytest

from videogen.data.frame_transform import FrameResizer


def test_resizes_to_160x120() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    out = FrameResizer(width=160, height=120)(frame)

    assert out.shape == (120, 160, 3)
    assert out.dtype == np.uint8


def test_resize_keeps_edges_instead_of_cropping() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :10] = 255
    frame[:, -10:] = 255

    out = FrameResizer(width=160, height=120)(frame)

    assert out[:, 0].max() > 0
    assert out[:, -1].max() > 0


def test_upscales_smaller_frames() -> None:
    frame = np.full((48, 64, 3), 64, dtype=np.uint8)

    out = FrameResizer(width=160, height=120)(frame)

    assert out.shape == (120, 160, 3)


def test_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="frame"):
        FrameResizer(width=160, height=120)(
            np.zeros((240, 320), dtype=np.uint8)
        )


def test_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        FrameResizer(width=0, height=120)
