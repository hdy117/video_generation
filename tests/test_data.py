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
