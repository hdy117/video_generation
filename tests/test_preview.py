"""Tests for data preview rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from videogen.data.captions import CLASS_NAMES
from videogen.utils.preview import DataPreviewWriter


def test_saves_clip_grid(tmp_path: Path) -> None:
    clips = np.zeros((2, 50, 128, 128, 3), dtype=np.uint8)
    clips[:, ::10] = 128
    path = tmp_path / "grid.png"

    DataPreviewWriter().save_clip_grid(
        path,
        clips=clips,
        labels=[0, 6],
        class_names=CLASS_NAMES,
        target_fps=10.0,
    )

    assert path.exists()
    assert path.stat().st_size > 1000


def test_saves_duration_histogram(tmp_path: Path) -> None:
    path = tmp_path / "durations.png"

    DataPreviewWriter().save_duration_histogram(
        path,
        durations={"train": [3.0, 5.0, 6.5], "test": [2.0, 7.0]},
    )

    assert path.exists()
    assert path.stat().st_size > 1000
