"""Unit tests for temporal sampling and clip building."""

from __future__ import annotations

import random

import numpy as np
import pytest

from videogen.data.frame_sampling import TemporalSampler
from videogen.data.frame_transform import FrameResizer
from videogen.data.preprocess import ClipPreprocessor, ShortClipError


def _indexed_frames(
    num_frames: int, height: int = 24, width: int = 32
) -> np.ndarray:
    """Frames whose every pixel encodes the frame index."""
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        frames[i] = i % 256
    return frames


# ---------------------------------------------------------------------------
# TemporalSampler
# ---------------------------------------------------------------------------


def test_sampler_maps_10hz_targets_to_25fps_source() -> None:
    sampler = TemporalSampler(num_frames=50, target_fps=10.0)

    indices = sampler.sample_indices(
        num_source_frames=250, source_fps=25.0, start_s=1.0
    )

    assert indices.shape == (50,)
    assert indices.dtype == np.int64
    assert indices[:5].tolist() == [25, 28, 30, 33, 35]
    assert indices[-1] == 148


def test_sampler_marks_targets_beyond_source_end() -> None:
    sampler = TemporalSampler(num_frames=10, target_fps=10.0)

    indices = sampler.sample_indices(
        num_source_frames=20, source_fps=10.0, start_s=1.5
    )

    assert indices[:5].tolist() == [15, 16, 17, 18, 19]
    assert np.all(indices[5:] == -1)


def test_sampler_rejects_non_positive_fps() -> None:
    sampler = TemporalSampler(num_frames=50, target_fps=10.0)

    with pytest.raises(ValueError, match="source_fps"):
        sampler.sample_indices(num_source_frames=100, source_fps=0.0)


def test_sampler_rejects_negative_start() -> None:
    sampler = TemporalSampler(num_frames=50, target_fps=10.0)

    with pytest.raises(ValueError, match="start_s"):
        sampler.sample_indices(num_source_frames=100, source_fps=25.0, start_s=-0.1)


# ---------------------------------------------------------------------------
# ClipPreprocessor
# ---------------------------------------------------------------------------


def _preprocessor() -> ClipPreprocessor:
    return ClipPreprocessor(
        TemporalSampler(num_frames=50, target_fps=10.0),
        FrameResizer(width=160, height=120),
    )


def test_short_clip_is_rejected_instead_of_padded() -> None:
    frames = _indexed_frames(num_frames=30)  # 3 s at 10 fps

    with pytest.raises(ShortClipError, match="shorter than"):
        _preprocessor().build(frames, source_fps=10.0, rng=random.Random(0))


def test_exactly_five_seconds_is_accepted() -> None:
    frames = _indexed_frames(num_frames=50)

    clip = _preprocessor().build(frames, source_fps=10.0, rng=random.Random(1))

    assert clip.frames.shape == (50, 120, 160, 3)
    assert clip.frames.dtype == np.uint8
    assert clip.start_s == 0.0
    assert clip.frames[:, 0, 0, 0].tolist() == list(range(50))


def test_long_clip_keeps_original_resolution() -> None:
    frames = _indexed_frames(num_frames=100)  # 10 s at 10 fps
    preprocessor = _preprocessor()
    rng = random.Random(0)

    clip = preprocessor.build(frames, source_fps=10.0, rng=rng)

    assert clip.frames.shape == (50, 120, 160, 3)
    assert 0.0 <= clip.start_s <= 5.0
    first = int(np.floor(clip.start_s * 10.0 + 0.5))
    assert clip.frames[:, 0, 0, 0].tolist() == list(range(first, first + 50))


def test_build_is_deterministic_for_same_seed() -> None:
    frames = _indexed_frames(num_frames=100)
    preprocessor = _preprocessor()

    clip_a = preprocessor.build(frames, source_fps=10.0, rng=random.Random(42))
    clip_b = preprocessor.build(frames, source_fps=10.0, rng=random.Random(42))

    assert clip_a.start_s == clip_b.start_s
    assert np.array_equal(clip_a.frames, clip_b.frames)


def test_build_varies_window_with_seed() -> None:
    frames = _indexed_frames(num_frames=100)
    preprocessor = _preprocessor()

    clip_a = preprocessor.build(frames, source_fps=10.0, rng=random.Random(1))
    clip_b = preprocessor.build(frames, source_fps=10.0, rng=random.Random(2))

    assert clip_a.start_s != clip_b.start_s


def test_build_rejects_empty_video() -> None:
    with pytest.raises(ValueError, match="empty"):
        _preprocessor().build(
            np.zeros((0, 24, 32, 3), dtype=np.uint8),
            source_fps=25.0,
            rng=random.Random(0),
        )


def test_build_rejects_wrong_frame_shape() -> None:
    with pytest.raises(ValueError, match="frames"):
        _preprocessor().build(
            np.zeros((100, 24, 32), dtype=np.uint8),
            source_fps=10.0,
            rng=random.Random(0),
        )
