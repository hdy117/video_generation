"""Tests for VAE encode→decode reconstruction demo helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from vg.training.vae_recon import (
    ReconSample,
    VaeReconRunner,
    frames_to_video,
    make_compare_frames,
    make_diff_frames,
    save_recon_grid,
    select_demo_indices,
    select_stats_indices,
    summarize,
    video_to_frames,
)
from vg.utils.video_io import AvVideoReader


class _IdentityVae:
    """把输入视频按 4 帧时间下采样再上采样（模拟 encode→decode 形状变换）。"""

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        # [B, 3, T, H, W] -> [B, 3, (T-1)//4+1, H, W]（用前 3 通道当 3 通道 latent）
        b, c, t, h, w = video.shape
        indices = list(range(0, t, 4))
        return video[:, :, indices].clone()

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        b, c, tl, h, w = latent.shape
        frames = torch.stack(
            [latent[:, :, i // 4].clamp(-1, 1) for i in range(4 * tl - 3)], dim=2
        )
        return frames


def test_frames_video_round_trip() -> None:
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(5, 8, 8, 3), dtype=np.uint8)
    video = frames_to_video(frames)
    assert video.shape == (1, 3, 5, 8, 8)
    assert float(video.min()) >= -1.0 and float(video.max()) <= 1.0
    back = video_to_frames(video)
    assert np.array_equal(back, frames)


def test_frames_to_video_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        frames_to_video(np.zeros((5, 8, 8), dtype=np.uint8))


def test_video_to_frames_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        video_to_frames(torch.zeros(4, 5, 8, 8))


def test_diff_frames_gain_and_clamp() -> None:
    orig = np.full((2, 4, 4, 3), 100, dtype=np.uint8)
    recon = np.full((2, 4, 4, 3), 110, dtype=np.uint8)
    diff = make_diff_frames(orig, recon, gain=4.0)
    assert diff.shape == orig.shape
    assert diff.dtype == np.uint8
    assert int(diff.max()) == 40
    huge = make_diff_frames(orig, np.full_like(orig, 250), gain=10.0)
    assert int(huge.max()) == 255


def test_make_compare_frames_layout() -> None:
    orig = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    recon = np.full((3, 8, 8, 3), 255, dtype=np.uint8)
    frames = make_compare_frames(orig, recon, psnr_db=30.0)
    # 3 panels + 2 separators of width 4
    assert frames.shape == (3, 8, 3 * 8 + 8, 3)
    assert frames.dtype == np.uint8


def test_save_recon_grid_writes_png(tmp_path: Path) -> None:
    orig = np.zeros((10, 8, 8, 3), dtype=np.uint8)
    recon = np.full((10, 8, 8, 3), 64, dtype=np.uint8)
    path = tmp_path / "grid.png"
    save_recon_grid(path, orig, recon, "title", num_frames=3)
    assert path.exists()
    assert path.stat().st_size > 100


def test_select_demo_indices_classes_and_extremes() -> None:
    labels = np.array([2, 0, 1, 0, 2])
    lengths = np.array([5, 9, 3, 7, 4])
    # class 0 -> idx 1; class 1 -> idx 2; class 2 -> idx 0; + shortest idx 2 + longest idx 1
    assert select_demo_indices(labels, lengths, [0, 1, 2]) == [1, 2, 0]


def test_select_demo_indices_missing_class_skipped() -> None:
    labels = np.array([0, 0, 0])
    lengths = np.array([5, 5, 5])
    assert select_demo_indices(labels, lengths, [7]) == [0]


def test_select_stats_indices_even_per_class() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert select_stats_indices(labels, 2) == [0, 3, 4, 7]
    assert select_stats_indices(labels, 0) == []
    assert select_stats_indices(labels, 10) == list(range(8))


def test_summarize_stats() -> None:
    stats = summarize([20.0, 30.0, 40.0], [0.8, 0.9, 0.95])
    assert stats.num_clips == 3
    assert stats.psnr_mean == pytest.approx(30.0)
    assert stats.psnr_median == pytest.approx(30.0)
    assert stats.psnr_min == 20.0
    assert stats.psnr_max == 40.0
    assert stats.ssim_mean == pytest.approx(0.8833333, abs=1e-5)
    assert stats.to_dict()["num_clips"] == 3


def test_summarize_rejects_empty() -> None:
    with pytest.raises(ValueError):
        summarize([], [])


def test_runner_demo_writes_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    # [N, T_max, H, W, 3] with per-clip valid length
    frames_array = rng.integers(0, 256, size=(2, 9, 8, 8, 3), dtype=np.uint8)
    lengths = np.array([9, 5], dtype=np.int32)
    labels = np.array([0, 1], dtype=np.int64)
    runner = VaeReconRunner(
        _IdentityVae(), class_names=("A", "B"), output_dir=tmp_path, fps=10.0
    )
    samples = runner.run_demo(
        frames_array, lengths, labels, [0, 1], write_videos=True
    )
    assert len(samples) == 2
    assert samples[0].frames == 9
    assert samples[0].latent_shape == (3, 3, 8, 8)
    assert samples[1].latent_shape == (3, 2, 8, 8)
    assert samples[0].video_path is not None
    assert (tmp_path / samples[0].video_path).is_file()
    assert (tmp_path / samples[0].grid_path).is_file()
    # decode 只重复有效帧（模拟 VAE 行为），PSNR/SSIM 为有限值
    assert math.isfinite(samples[0].psnr)
    assert 0.0 <= samples[0].ssim <= 1.0

    decoded = AvVideoReader().read(
        (tmp_path / samples[0].video_path).read_bytes()
    )
    assert decoded.frames.shape == (9, 8, 3 * 8 + 8, 3)

    stats = runner.run_stats(frames_array, lengths, [0, 1])
    assert stats.num_clips == 2


def test_runner_no_videos_skips_files(tmp_path: Path) -> None:
    frames_array = np.zeros((1, 5, 8, 8, 3), dtype=np.uint8)
    lengths = np.array([5], dtype=np.int32)
    labels = np.array([0], dtype=np.int64)
    runner = VaeReconRunner(
        _IdentityVae(), class_names=("A",), output_dir=tmp_path
    )
    samples = runner.run_demo(
        frames_array, lengths, labels, [0], write_videos=False
    )
    assert samples[0].video_path is None
    assert samples[0].grid_path is None
    assert not (tmp_path / "videos").exists()


def test_runner_uses_cached_latent(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    frames_array = rng.integers(0, 256, size=(1, 9, 8, 8, 3), dtype=np.uint8)
    lengths = np.array([9], dtype=np.int32)
    labels = np.array([0], dtype=np.int64)
    # _IdentityVae.encode 返回 [3, 3, 8, 8]；cached latents 用 [N, 3, L, 8, 8]
    cached = np.zeros((1, 3, 3, 8, 8), dtype=np.float16)
    runner = VaeReconRunner(
        _IdentityVae(), class_names=("A",), output_dir=tmp_path
    )
    samples = runner.run_demo(
        frames_array,
        lengths,
        labels,
        [0],
        cached_latents=cached,
        write_videos=False,
    )
    assert samples[0].psnr_cached_latent is not None
    assert samples[0].ssim_cached_latent is not None


def test_recon_sample_to_dict_fields() -> None:
    sample = ReconSample(
        index=1,
        label=2,
        class_name="C",
        frames=5,
        latent_shape=(16, 2, 15, 20),
        psnr=30.0,
        ssim=0.9,
    )
    payload = sample.to_dict()
    assert payload["latent_shape"] == [16, 2, 15, 20]
    assert payload["psnr_cached_latent"] is None
