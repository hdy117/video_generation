"""Tests for variable-length (T=4k+1) train preprocessing."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from vg.config import load_data_config
from vg.data.variable_train import VariableTrainPreprocessor
from vg.utils.video_io import AvVideoReader


def _preprocessor() -> VariableTrainPreprocessor:
    config = load_data_config(Path("configs/data_ucf101_51va.json"))
    return VariableTrainPreprocessor(config, AvVideoReader())


def test_choose_length_picks_largest_4k_plus_1() -> None:
    pre = _preprocessor()
    # 120 source frames @25fps (4.8s): M=48 -> T=45
    assert pre._choose_length(120, 25.0) == 45
    # 121 frames (4.84s): M=49 -> T=49
    assert pre._choose_length(121, 25.0) == 49
    # 40 frames (1.6s): M=16 < 37 -> 0（不纳入）
    assert pre._choose_length(40, 25.0) == 0
    # 95 frames (3.8s): M=38 -> T=37
    assert pre._choose_length(95, 25.0) == 37
    # 太短 (M=4) -> 0
    assert pre._choose_length(10, 25.0) == 0
    # 8s (200 frames @25fps): M=80 -> T=77
    assert pre._choose_length(200, 25.0) == 77
    # 很长 -> 上限 121（latent 31 帧）
    assert pre._choose_length(500, 25.0) == 121
    assert pre._choose_length(1000, 25.0) == 121


def test_sample_clip_pads_to_49_and_returns_valid_4k_plus_1() -> None:
    pre = _preprocessor()
    rng_np = np.random.default_rng(0)
    frames = rng_np.integers(0, 256, size=(121, 240, 320, 3), dtype=np.uint8)

    padded, t_len, start_s = pre._sample_clip(frames, 25.0, random.Random(0))

    # 121 frames @25fps ~4.84s -> M=49 -> T=49
    assert padded.shape == (121, 120, 160, 3)
    assert t_len == 49
    assert t_len % 4 == 1
    assert 0.0 <= start_s
    # 长 clip（12.4s）：上限 121 帧
    long_frames = np.zeros((310, 240, 320, 3), dtype=np.uint8)
    padded_long, t_long, _ = pre._sample_clip(
        long_frames, 25.0, random.Random(0)
    )
    assert t_long == 121
    assert padded_long.shape == (121, 120, 160, 3)
    # 较短 clip（95 帧/3.8s）：T=37，尾部 padding 为 0
    short = frames[:95]
    padded_short, t_short, _ = pre._sample_clip(short, 25.0, random.Random(0))
    assert t_short == 37
    assert padded_short.shape == (121, 120, 160, 3)
    assert int(padded_short[t_short:].sum()) == 0
    assert int(padded_short[:t_short].sum()) > 0
    # 不足 37 帧的 clip 不纳入
    try:
        pre._sample_clip(frames[:40], 25.0, random.Random(0))
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "too short" in str(exc)
