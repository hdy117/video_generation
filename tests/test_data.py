"""Tests for latent/text cache readers and LatentDataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vg.data.dataset import LatentDataset
from vg.data.text_cache import TextCache


def _make_cache(
    tmp_path: Path,
    *,
    num_items: int = 6,
    latent_shape: tuple[int, ...] = (2, 3, 4, 5),
    num_classes: int = 2,
    prompts_per_class: int = 2,
) -> Path:
    data_dir = tmp_path / "cache"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((num_items, *latent_shape)).astype(np.float16)
    labels = np.array([i % num_classes for i in range(num_items)], dtype=np.int64)
    np.save(data_dir / "latents_train.npy", latents)
    np.save(data_dir / "train_labels.npy", labels)
    np.save(data_dir / "latents_test.npy", latents[:2])
    np.save(data_dir / "test_labels.npy", labels[:2])

    rows = num_classes * prompts_per_class + 1
    embeds = rng.standard_normal((rows, 4, 8)).astype(np.float16)
    mask = np.ones((rows, 4), dtype=np.uint8)
    mask[:, 2:] = 0
    np.save(data_dir / "text_embeds.npy", embeds)
    np.save(data_dir / "text_mask.npy", mask)
    index = {
        "unconditional_row": rows - 1,
        "class_rows": {
            f"Class{i}": list(range(i * prompts_per_class, (i + 1) * prompts_per_class))
            for i in range(num_classes)
        },
        "prompts": [f"prompt {i}" for i in range(rows - 1)] + [""],
    }
    (data_dir / "text_index.json").write_text(json.dumps(index))
    return data_dir


def test_text_cache_metadata_and_get(tmp_path: Path) -> None:
    cache = TextCache(_make_cache(tmp_path))

    assert cache.num_rows == 5
    assert cache.unconditional_row == 4
    assert cache.class_names == ["Class0", "Class1"]
    assert cache.max_length == 4
    assert cache.text_dim == 8
    assert cache.class_rows(1) == [2, 3]
    assert cache.canonical_row(1) == 2
    assert cache.prompt(2) == "prompt 2"
    embed, mask = cache.get(2)
    assert embed.shape == (4, 8) and embed.dtype == torch.float32
    assert mask.shape == (4,) and mask.dtype == torch.bool
    assert mask.tolist() == [True, True, False, False]


def test_text_cache_rejects_out_of_range(tmp_path: Path) -> None:
    cache = TextCache(_make_cache(tmp_path))

    with pytest.raises(ValueError, match="label"):
        cache.class_rows(2)
    with pytest.raises(ValueError, match="row"):
        cache.get(5)


def test_latent_dataset_item_shapes(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train", prompt_dropout=0.0, seed=0)

    assert len(dataset) == 6
    assert dataset.latent_shape == (2, 3, 4, 5)
    item = dataset[0]

    assert item["latent"].shape == (2, 3, 4, 5)
    assert item["latent"].dtype == torch.float32
    assert item["text_embed"].shape == (4, 8)
    assert item["text_mask"].shape == (4,)
    assert item["text_mask"].dtype == torch.bool
    assert int(item["label"]) == 0
    assert int(item["text_row"]) in [0, 1]


def test_latent_dataset_prompt_dropout_uses_unconditional_row(
    tmp_path: Path,
) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train", prompt_dropout=1.0, seed=0)

    rows = {int(dataset[i]["text_row"]) for i in range(len(dataset))}

    assert rows == {4}


def test_latent_dataset_max_items_and_negative_index(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train", max_items=3)

    assert len(dataset) == 3
    assert torch.equal(dataset[-1]["latent"], dataset[2]["latent"])
    with pytest.raises(IndexError):
        dataset[3]


def test_latent_dataset_rejects_missing_files_and_bad_args(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LatentDataset(tmp_path / "missing", split="train")
    data_dir = _make_cache(tmp_path)
    with pytest.raises(ValueError, match="prompt_dropout"):
        LatentDataset(data_dir, prompt_dropout=1.5)


def test_latent_dataset_explicit_indices(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train", indices=[4, 1])

    assert len(dataset) == 2
    full = LatentDataset(data_dir, split="train")
    assert torch.equal(dataset[0]["latent"], full[4]["latent"])
    assert torch.equal(dataset[1]["latent"], full[1]["latent"])
    with pytest.raises(ValueError, match="out of range"):
        LatentDataset(data_dir, split="train", indices=[6])


def test_dataset_and_text_cache_are_resident_in_memory(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train")

    # 常驻内存：不是 np.memmap
    assert not isinstance(dataset._latents, np.memmap)
    assert not isinstance(dataset.text_cache._embeds, np.memmap)
    item = dataset[0]
    assert item["latent"].dtype == torch.float32
    assert item["text_embed"].dtype == torch.float32
    assert item["text_mask"].dtype == torch.bool


def test_dataset_reseed_makes_prompt_choice_reproducible(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    dataset = LatentDataset(data_dir, split="train", prompt_dropout=0.5, seed=7)

    dataset.reseed(123)
    first = [int(dataset[i]["text_row"]) for i in range(6)]
    dataset.reseed(123)
    second = [int(dataset[i]["text_row"]) for i in range(6)]
    assert first == second


def test_latent_dataset_labels_filter_and_class_indices(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    full = LatentDataset(data_dir, split="train")
    # _make_cache: labels = i % 2 -> class 0 有 3 条、class 1 有 3 条
    assert full.class_indices == (0, 1)

    only_one = LatentDataset(data_dir, split="train", labels=[1])
    assert len(only_one) == 3
    assert only_one.class_indices == (1,)
    assert [int(only_one[i]["label"]) for i in range(3)] == [1, 1, 1]
    # 保留原始行顺序：对应 full 的 1,3,5
    assert torch.equal(only_one[0]["latent"], full[1]["latent"])
    assert torch.equal(only_one[1]["latent"], full[3]["latent"])

    # labels 与 indices 组合时在 indices 子集内过滤
    combo = LatentDataset(
        data_dir, split="train", indices=[0, 1, 2, 3], labels=[1]
    )
    assert len(combo) == 2
    assert [int(combo[i]["label"]) for i in range(2)] == [1, 1]

    with pytest.raises(ValueError, match="labels filter"):
        LatentDataset(data_dir, split="train", labels=[5])
    with pytest.raises(ValueError, match="non-empty"):
        LatentDataset(data_dir, split="train", labels=[])


def test_latent_dataset_valid_frames_from_lengths_file(tmp_path: Path) -> None:
    data_dir = _make_cache(tmp_path)
    lengths = np.array([3, 2, 1, 3, 2, 1], dtype=np.int64)
    np.save(data_dir / "latent_lengths_train.npy", lengths)

    dataset = LatentDataset(data_dir, split="train", prompt_dropout=0.0, seed=0)
    assert [int(dataset[i]["valid_frames"]) for i in range(6)] == [3, 2, 1, 3, 2, 1]
    # test split 没有 lengths 文件 -> 全部按完整 latent 帧数
    test_ds = LatentDataset(data_dir, split="test", prompt_dropout=0.0, seed=0)
    assert int(test_ds[0]["valid_frames"]) == 3

    np.save(data_dir / "latent_lengths_train.npy", np.array([4, 1, 1, 1, 1, 1]))
    with pytest.raises(ValueError, match="latent lengths"):
        LatentDataset(data_dir, split="train")
