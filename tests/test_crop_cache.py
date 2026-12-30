"""Tests for 49-frame crop latent cache (window/stride/overlap rules)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vg.data.crop_cache import (
    CropLatentCachePipeline,
    CropLatentCacheReport,
    crop_starts,
)


class _FakeVae:
    """把 49 帧 crop [B,3,49,H,W] 编码成 [B,2,13,H//8,W//8]（取前两通道均值）。"""

    temporal_stride = 4
    spatial_stride = 8
    z_dim = 2
    device = "cpu"
    dtype = "float32"

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = video.shape
        assert t % 4 == 1
        # 帧索引 0, 4, 8, ... -> l = (t - 1) // 4 + 1 帧；空间 8x 下采样
        return video[:, :2, ::4, ::8, ::8].clone()


def test_crop_starts_basic_and_overlap_rule() -> None:
    # 49 帧窗口，stride 28 -> 重叠 21 <= 24.5
    assert crop_starts(49, 49, 28) == [0]
    assert crop_starts(77, 49, 28) == [0, 28]
    assert crop_starts(121, 49, 28) == [0, 28, 56]
    assert crop_starts(48, 49, 28) == []
    # 重叠超过一半被拒绝：stride 24 -> overlap 25 > 24.5
    with pytest.raises(ValueError, match="overlap"):
        crop_starts(100, 49, 24)
    with pytest.raises(ValueError, match="T % 4 == 1"):
        crop_starts(100, 50, 28)
    with pytest.raises(ValueError, match="stride_frames"):
        crop_starts(100, 49, 0)


def _make_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(0)
    # 3 条 clip：T=49, T=77, T=37（最后一条 < 49 无 crop）
    clips = np.zeros((3, 121, 16, 16, 3), dtype=np.uint8)
    for i in range(3):
        clips[i, :, :, :, :] = rng.integers(0, 256, size=(121, 16, 16, 3), dtype=np.uint8)
    np.save(source / "train.npy", clips)
    np.save(source / "train_lengths.npy", np.array([49, 77, 37], dtype=np.int32))
    np.save(source / "train_labels.npy", np.array([0, 1, 0], dtype=np.int64))
    np.save(source / "test.npy", clips[:2])
    np.save(source / "test_lengths.npy", np.array([49, 77], dtype=np.int32))
    np.save(source / "test_labels.npy", np.array([0, 1], dtype=np.int64))
    return source


def _make_base_cache(tmp_path: Path) -> Path:
    base = tmp_path / "base_cache"
    base.mkdir()
    np.save(base / "text_embeds.npy", np.zeros((3, 4, 8), dtype=np.float16))
    np.save(base / "text_mask.npy", np.ones((3, 4), dtype=np.uint8))
    (base / "text_index.json").write_text(json.dumps({"unconditional_row": 2}))
    return base


def test_pipeline_writes_crop_cache(tmp_path: Path) -> None:
    source = _make_source(tmp_path)
    base = _make_base_cache(tmp_path)
    out = tmp_path / "crop_cache"
    pipeline = CropLatentCachePipeline(
        source_dir=source,
        base_cache_dir=base,
        output_dir=out,
        vae=_FakeVae(),
        window_frames=49,
        stride_frames=28,
        splits=("train", "test"),
        batch_size=2,
    )
    report = pipeline.run()
    assert isinstance(report, CropLatentCacheReport)
    # train: clip0 (T=49) -> 1 crop, clip1 (T=77) -> 2 crops, clip2 (T=37) -> 0
    assert report.split_counts == {"train": 3, "test": 3}
    assert report.split_clip_counts == {"train": 2, "test": 2}
    assert report.latent_shape == (2, 13, 2, 2)
    assert report.overlap_frames == 21

    latents = np.load(out / "latents_train.npy")
    assert latents.shape == (3, 2, 13, 2, 2)
    assert latents.dtype == np.float16
    labels = np.load(out / "train_labels.npy")
    assert labels.tolist() == [0, 1, 1]
    lengths = np.load(out / "latent_lengths_train.npy")
    assert lengths.tolist() == [13, 13, 13]
    assert np.load(out / "train_crop_clip_index.npy").tolist() == [0, 1, 1]
    assert np.load(out / "train_crop_start_frame.npy").tolist() == [0, 0, 28]
    # 文本缓存被复制
    assert (out / "text_embeds.npy").is_file()
    assert (out / "text_mask.npy").is_file()
    assert (out / "text_index.json").is_file()
    meta = json.loads((out / "cache_meta.json").read_text())
    assert meta["window_frames"] == 49
    assert meta["stride_frames"] == 28
    assert meta["overlap_frames"] == 21
    assert meta["split_counts"] == {"train": 3, "test": 3}


def test_pipeline_class_filter_and_no_crops(tmp_path: Path) -> None:
    source = _make_source(tmp_path)
    base = _make_base_cache(tmp_path)
    out = tmp_path / "crop_cache_cls1"
    pipeline = CropLatentCachePipeline(
        source_dir=source,
        base_cache_dir=base,
        output_dir=out,
        vae=_FakeVae(),
        window_frames=49,
        stride_frames=28,
        splits=("train",),
        batch_size=2,
        class_indices=[1],
    )
    report = pipeline.run()
    # class 1 只有 clip1 (T=77) -> 2 crops
    assert report.split_counts == {"train": 2}
    assert report.split_clip_counts == {"train": 1}

    with pytest.raises(ValueError, match="no clips match class_indices"):
        CropLatentCachePipeline(
            source_dir=source,
            base_cache_dir=base,
            output_dir=tmp_path / "bad",
            vae=_FakeVae(),
            window_frames=49,
            stride_frames=28,
            splits=("train",),
            class_indices=[5],
        ).run()


def test_pipeline_rejects_when_no_clip_long_enough(tmp_path: Path) -> None:
    source = tmp_path / "short_source"
    source.mkdir()
    np.save(source / "train.npy", np.zeros((2, 121, 16, 16, 3), dtype=np.uint8))
    np.save(source / "train_lengths.npy", np.array([37, 41], dtype=np.int32))
    np.save(source / "train_labels.npy", np.array([0, 1], dtype=np.int64))
    base = _make_base_cache(tmp_path)
    with pytest.raises(ValueError, match="no clips long enough"):
        CropLatentCachePipeline(
            source_dir=source,
            base_cache_dir=base,
            output_dir=tmp_path / "bad_short",
            vae=_FakeVae(),
            window_frames=49,
            stride_frames=28,
            splits=("train",),
        ).run()


def test_pipeline_rejects_bad_overlap(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="overlap"):
        CropLatentCachePipeline(
            source_dir=tmp_path,
            base_cache_dir=tmp_path,
            output_dir=tmp_path / "out",
            vae=_FakeVae(),
            window_frames=49,
            stride_frames=24,
        )


def test_pipeline_rejects_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CropLatentCachePipeline(
            source_dir=tmp_path,
            base_cache_dir=tmp_path,
            output_dir=tmp_path / "out",
            vae=_FakeVae(),
            window_frames=49,
            stride_frames=28,
            splits=("train",),
        ).run()
