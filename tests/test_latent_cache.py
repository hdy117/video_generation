"""Tests for latent/text cache config and pipeline."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import json
from transformers import CLIPTextConfig as HFClipTextConfig
from transformers import CLIPTextModel, CLIPTokenizer
from transformers import logging as hf_logging

from vg.config import (
    ClipTextConfig,
    LatentCacheConfig,
    WanVaeConfig,
    load_latent_cache_config,
)
from vg.data.captions import CLASS_NAMES
from vg.data.latent_cache import LatentCachePipeline, LatentCacheReport
from vg.models.clip_text_encoder import ClipTextEncoder
from vg.models.wan_vae import WanVaeAdapter, load_wan_vae_module

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")

WAN_VAE_MODULE_PATH: Path = Path("vae/wan2.1/wan/modules/vae.py")
NUM_PROMPTS: int = 51 * 7 + 1
TEXT_MAX_LENGTH: int = 16
TEXT_HIDDEN: int = 16
ENCODE_FRAMES: int = 5
HEIGHT: int = 8
WIDTH: int = 8


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload))
    return path


def _base_json() -> dict:
    return {
        "source_dir": "data/processed/ucf101_51va",
        "output_dir": "data/latents/ucf101_51va",
        "splits": ["train", "test"],
        "encode_frames": 49,
        "batch_size": 8,
        "save_dtype": "float16",
        "vae": {
            "vae_checkpoint": "vae/wan2.1/ckpt/Wan2.1_VAE.pth",
            "vae_module_path": "vae/wan2.1/wan/modules/vae.py",
            "z_dim": 16,
            "device": "cuda",
            "dtype": "bfloat16",
        },
        "text": {
            "model_dir": "ckpt/clip-vit-base-patch32",
            "max_length": 77,
            "device": "cuda",
            "dtype": "bfloat16",
        },
    }


def test_load_latent_cache_config_parses_nested_sections(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "cache.json", _base_json())

    config = load_latent_cache_config(path)

    assert isinstance(config, LatentCacheConfig)
    assert config.source_dir == Path("data/processed/ucf101_51va")
    assert config.output_dir == Path("data/latents/ucf101_51va")
    assert config.splits == ("train", "test")
    assert config.encode_frames == 49
    assert config.batch_size == 8
    assert config.save_dtype == "float16"
    assert config.vae.z_dim == 16
    assert config.text.model_dir == Path("ckpt/clip-vit-base-patch32")
    assert config.text.max_length == 77


def test_load_latent_cache_config_rejects_missing_sections(tmp_path: Path) -> None:
    payload = _base_json()
    del payload["text"]
    path = _write_json(tmp_path / "bad.json", payload)

    with pytest.raises(ValueError, match="text"):
        load_latent_cache_config(path)


def test_load_latent_cache_config_rejects_bad_encode_frames(
    tmp_path: Path,
) -> None:
    payload = _base_json()
    payload["encode_frames"] = 50
    path = _write_json(tmp_path / "bad.json", payload)

    with pytest.raises(ValueError, match="T % 4 == 1"):
        load_latent_cache_config(path)


def test_load_latent_cache_config_rejects_bad_batch_size(tmp_path: Path) -> None:
    payload = _base_json()
    payload["batch_size"] = 0
    path = _write_json(tmp_path / "bad.json", payload)

    with pytest.raises(ValueError, match="batch_size"):
        load_latent_cache_config(path)


def test_load_latent_cache_config_rejects_bad_save_dtype(
    tmp_path: Path,
) -> None:
    payload = _base_json()
    payload["save_dtype"] = "int8"
    path = _write_json(tmp_path / "bad.json", payload)

    with pytest.raises(ValueError, match="save_dtype"):
        load_latent_cache_config(path)


def test_config_file_in_repo_is_valid() -> None:
    config = load_latent_cache_config(Path("configs/latent_cache.json"))

    assert config.encode_frames == 49
    assert config.splits == ("train", "test")
    assert config.text.max_length == 77


# ---------------------------------------------------------------------------
# Pipeline fixtures: tiny WanVAE_ + tiny CLIP text model + tiny synthetic data.


@pytest.fixture(scope="module")
def tiny_vae() -> WanVaeAdapter:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    module = load_wan_vae_module(WAN_VAE_MODULE_PATH)
    model = module.WanVAE_(
        dim=4,
        z_dim=16,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
    )
    scale = [
        torch.zeros(16, dtype=torch.float32),
        torch.ones(16, dtype=torch.float32),
    ]
    return WanVaeAdapter(model, scale, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def tiny_clip_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("tiny_clip_cache")
    tokens = ["<|startoftext|>", "<|endoftext|>"]
    for char in "abcdefghijklmnopqrstuvwxyz":
        tokens.extend([char, f"{char}</w>"])
    vocab = {token: index for index, token in enumerate(tokens)}
    (directory / "vocab.json").write_text(json.dumps(vocab))
    (directory / "merges.txt").write_text("#version: 0.2\n")
    CLIPTokenizer(
        vocab_file=str(directory / "vocab.json"),
        merges_file=str(directory / "merges.txt"),
    ).save_pretrained(str(directory))
    model = CLIPTextModel(
        HFClipTextConfig(
            vocab_size=len(vocab),
            hidden_size=TEXT_HIDDEN,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=TEXT_MAX_LENGTH,
            bos_token_id=0,
            eos_token_id=1,
        )
    )
    model.save_pretrained(str(directory))
    return directory


def _make_source(tmp_path: Path, counts: dict[str, int]) -> Path:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    rng = np.random.default_rng(0)
    for split, count in counts.items():
        clips = rng.integers(
            0, 256, size=(count, 50, HEIGHT, WIDTH, 3), dtype=np.uint8
        )
        np.save(source_dir / f"{split}.npy", clips)
        np.save(
            source_dir / f"{split}_labels.npy",
            np.arange(count, dtype=np.int64),
        )
    (source_dir / "captions.json").write_text(
        json.dumps(
            {
                "class_names": list(CLASS_NAMES),
                "templates": [],
                "prompts": {
                    name: [f"prompt {j} for {name.lower()}" for j in range(7)]
                    for name in CLASS_NAMES
                },
            }
        )
    )
    return source_dir


def _make_config(
    source_dir: Path, output_dir: Path, tiny_clip_dir: Path
) -> LatentCacheConfig:
    return LatentCacheConfig(
        source_dir=source_dir,
        output_dir=output_dir,
        vae=WanVaeConfig(
            vae_checkpoint=Path("unused.pth"),
            vae_module_path=WAN_VAE_MODULE_PATH,
            device="cpu",
            dtype="float32",
        ),
        text=ClipTextConfig(
            model_dir=tiny_clip_dir,
            max_length=TEXT_MAX_LENGTH,
            device="cpu",
            dtype="float32",
        ),
        splits=("train", "test"),
        encode_frames=ENCODE_FRAMES,
        batch_size=2,
    )


@pytest.fixture
def pipeline_inputs(tmp_path: Path, tiny_clip_dir: Path) -> tuple[LatentCacheConfig, Path, ClipTextEncoder]:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = _make_source(tmp_path, {"train": 3, "test": 1})
    output_dir = tmp_path / "cache"
    config = _make_config(source_dir, output_dir, tiny_clip_dir)
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )
    return config, output_dir, text_encoder


def test_pipeline_writes_latents_text_and_meta(
    pipeline_inputs: tuple[LatentCacheConfig, Path, ClipTextEncoder],
    tiny_vae: WanVaeAdapter,
) -> None:
    config, output_dir, text_encoder = pipeline_inputs
    pipeline = LatentCachePipeline(config, vae=tiny_vae, text_encoder=text_encoder)

    report = pipeline.run()

    assert isinstance(report, LatentCacheReport)
    assert report.split_counts == {"train": 3, "test": 1}
    assert report.latent_shape == (16, 2, 1, 1)
    assert report.text_rows == NUM_PROMPTS

    latents = np.load(output_dir / "latents_train.npy", mmap_mode="r")
    assert latents.shape == (3, 16, 2, 1, 1)
    assert latents.dtype == np.float16
    assert np.isfinite(latents).all()
    assert np.load(output_dir / "latents_test.npy").shape == (1, 16, 2, 1, 1)

    # Labels are copied alongside the latents for training-time indexing.
    assert np.array_equal(
        np.load(output_dir / "train_labels.npy"), np.asarray([0, 1, 2])
    )
    assert np.array_equal(np.load(output_dir / "test_labels.npy"), np.asarray([0]))

    embeds = np.load(output_dir / "text_embeds.npy")
    assert embeds.shape == (NUM_PROMPTS, TEXT_MAX_LENGTH, TEXT_HIDDEN)
    assert embeds.dtype == np.float16
    assert np.isfinite(embeds).all()
    mask = np.load(output_dir / "text_mask.npy")
    assert mask.shape == (NUM_PROMPTS, TEXT_MAX_LENGTH)
    assert mask.dtype == np.uint8
    assert mask[report.text_rows - 1].sum() == 2  # empty CFG prompt

    index = json.loads((output_dir / "text_index.json").read_text())
    assert index["unconditional_row"] == NUM_PROMPTS - 1
    assert index["class_rows"]["ApplyEyeMakeup"] == list(range(7))
    assert index["class_rows"]["ApplyLipstick"] == list(range(7, 14))
    assert len(index["prompts"]) == NUM_PROMPTS
    assert index["prompts"][-1] == ""

    meta = json.loads((output_dir / "cache_meta.json").read_text())
    assert meta["latent_shape"] == [16, 2, 1, 1]
    assert meta["encode_frames"] == ENCODE_FRAMES
    assert meta["split_counts"] == {"train": 3, "test": 1}
    assert len(meta["latent_stats"]["train"]["mean"]) == 16
    assert len(meta["latent_stats"]["train"]["std"]) == 16
    assert all(np.isfinite(v) for v in meta["latent_stats"]["train"]["mean"])


def test_latent_values_match_direct_vae_encode(
    pipeline_inputs: tuple[LatentCacheConfig, Path, ClipTextEncoder],
    tiny_vae: WanVaeAdapter,
) -> None:
    config, output_dir, text_encoder = pipeline_inputs
    LatentCachePipeline(config, vae=tiny_vae, text_encoder=text_encoder).run()

    clips = np.load(config.source_dir / "train.npy", mmap_mode="r")
    video = (
        torch.from_numpy(np.array(clips[0, :ENCODE_FRAMES]))
        .permute(3, 0, 1, 2)
        .float()
        / 127.5
        - 1.0
    ).unsqueeze(0)
    expected = tiny_vae.encode(video).half().numpy()[0]
    actual = np.load(output_dir / "latents_train.npy")[0]
    np.testing.assert_allclose(actual, expected, atol=1e-3)


def test_pipeline_handles_tail_batch(
    tmp_path: Path, tiny_clip_dir: Path, tiny_vae: WanVaeAdapter
) -> None:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = _make_source(tmp_path, {"train": 5, "test": 1})
    output_dir = tmp_path / "cache"
    config = _make_config(source_dir, output_dir, tiny_clip_dir)
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )

    report = LatentCachePipeline(
        config, vae=tiny_vae, text_encoder=text_encoder
    ).run()

    assert report.split_counts["train"] == 5
    assert np.load(output_dir / "latents_train.npy").shape[0] == 5


def test_pipeline_rejects_split_shorter_than_encode_frames(
    tmp_path: Path, tiny_clip_dir: Path, tiny_vae: WanVaeAdapter
) -> None:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = tmp_path / "short"
    source_dir.mkdir()
    np.save(
        source_dir / "train.npy",
        np.zeros((2, 3, HEIGHT, WIDTH, 3), dtype=np.uint8),
    )
    np.save(source_dir / "train_labels.npy", np.asarray([0, 1]))
    (source_dir / "captions.json").write_text(
        json.dumps(
            {
                "class_names": list(CLASS_NAMES),
                "templates": [],
                "prompts": {name: ["x"] for name in CLASS_NAMES},
            }
        )
    )
    config = LatentCacheConfig(
        source_dir=source_dir,
        output_dir=tmp_path / "cache",
        vae=WanVaeConfig(
            vae_checkpoint=Path("unused.pth"),
            vae_module_path=WAN_VAE_MODULE_PATH,
            device="cpu",
            dtype="float32",
        ),
        text=ClipTextConfig(
            model_dir=tiny_clip_dir,
            max_length=TEXT_MAX_LENGTH,
            device="cpu",
            dtype="float32",
        ),
        splits=("train",),
        encode_frames=ENCODE_FRAMES,
        batch_size=2,
    )
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )

    with pytest.raises(ValueError, match="encode_frames"):
        LatentCachePipeline(
            config, vae=tiny_vae, text_encoder=text_encoder
        ).run()


def test_pipeline_rejects_missing_source_split(
    tmp_path: Path, tiny_clip_dir: Path, tiny_vae: WanVaeAdapter
) -> None:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = tmp_path / "missing"
    source_dir.mkdir()
    (source_dir / "captions.json").write_text(
        json.dumps(
            {
                "class_names": list(CLASS_NAMES),
                "templates": [],
                "prompts": {name: ["x"] for name in CLASS_NAMES},
            }
        )
    )
    config = LatentCacheConfig(
        source_dir=source_dir,
        output_dir=tmp_path / "cache",
        vae=WanVaeConfig(
            vae_checkpoint=Path("unused.pth"),
            vae_module_path=WAN_VAE_MODULE_PATH,
            device="cpu",
            dtype="float32",
        ),
        text=ClipTextConfig(
            model_dir=tiny_clip_dir,
            max_length=TEXT_MAX_LENGTH,
            device="cpu",
            dtype="float32",
        ),
        splits=("train",),
    )
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )

    with pytest.raises(FileNotFoundError, match="train.npy"):
        LatentCachePipeline(
            config, vae=tiny_vae, text_encoder=text_encoder
        ).run()


def test_pipeline_rejects_missing_captions(
    tmp_path: Path, tiny_clip_dir: Path, tiny_vae: WanVaeAdapter
) -> None:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = tmp_path / "nocap"
    source_dir.mkdir()
    np.save(
        source_dir / "train.npy",
        np.zeros((2, 50, HEIGHT, WIDTH, 3), dtype=np.uint8),
    )
    np.save(source_dir / "train_labels.npy", np.asarray([0, 1]))
    config = LatentCacheConfig(
        source_dir=source_dir,
        output_dir=tmp_path / "cache",
        vae=WanVaeConfig(
            vae_checkpoint=Path("unused.pth"),
            vae_module_path=WAN_VAE_MODULE_PATH,
            device="cpu",
            dtype="float32",
        ),
        text=ClipTextConfig(
            model_dir=tiny_clip_dir,
            max_length=TEXT_MAX_LENGTH,
            device="cpu",
            dtype="float32",
        ),
        splits=("train",),
    )
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )

    with pytest.raises(FileNotFoundError, match="captions.json"):
        LatentCachePipeline(
            config, vae=tiny_vae, text_encoder=text_encoder
        ).run()


def test_pipeline_variable_lengths_padding_and_lengths_file(
    tmp_path: Path, tiny_clip_dir: Path, tiny_vae: WanVaeAdapter
) -> None:
    if not WAN_VAE_MODULE_PATH.is_file():
        pytest.skip("Wan2.1 source tree not available")
    source_dir = tmp_path / "var_source"
    source_dir.mkdir()
    rng = np.random.default_rng(0)
    # 最大 5 帧（4k+1），3 条：T=5, T=1, T=5
    clips = rng.integers(0, 256, size=(3, 5, HEIGHT, WIDTH, 3), dtype=np.uint8)
    np.save(source_dir / "train.npy", clips)
    np.save(source_dir / "train_labels.npy", np.arange(3, dtype=np.int64))
    np.save(source_dir / "train_lengths.npy", np.asarray([5, 1, 5], dtype=np.int32))
    (source_dir / "captions.json").write_text(
        json.dumps(
            {
                "class_names": list(CLASS_NAMES),
                "templates": [],
                "prompts": {
                    name: [f"prompt {j} for {name.lower()}" for j in range(7)]
                    for name in CLASS_NAMES
                },
            }
        )
    )
    output_dir = tmp_path / "var_cache"
    config = LatentCacheConfig(
        source_dir=source_dir,
        output_dir=output_dir,
        vae=WanVaeConfig(
            vae_checkpoint=Path("unused.pth"),
            vae_module_path=WAN_VAE_MODULE_PATH,
            device="cpu",
            dtype="float32",
        ),
        text=ClipTextConfig(
            model_dir=tiny_clip_dir,
            max_length=TEXT_MAX_LENGTH,
            device="cpu",
            dtype="float32",
        ),
        splits=("train",),
        encode_frames=5,
        batch_size=2,
    )
    text_encoder = ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=TEXT_MAX_LENGTH
    )

    report = LatentCachePipeline(
        config, vae=tiny_vae, text_encoder=text_encoder
    ).run()

    assert report.split_counts == {"train": 3}
    latents = np.load(output_dir / "latents_train.npy")
    lengths = np.load(output_dir / "latent_lengths_train.npy")
    assert latents.shape == (3, 16, 2, 1, 1)
    assert lengths.tolist() == [2, 1, 2]
    # 尾部 padding 帧为 0；有效帧匹配逐条直接编码
    assert float(np.abs(latents[1, :, 1]).max()) == 0.0
    for row, t_len in ((0, 5), (1, 1), (2, 5)):
        video = (
            torch.from_numpy(np.array(clips[row, :t_len]))
            .permute(3, 0, 1, 2)
            .float()
            / 127.5
            - 1.0
        ).unsqueeze(0)
        expected = tiny_vae.encode(video).half().numpy()[0]
        l_len = (t_len - 1) // 4 + 1
        np.testing.assert_allclose(
            latents[row, :, :l_len], expected, atol=1e-3
        )
    meta = json.loads((output_dir / "cache_meta.json").read_text())
    assert meta["latent_lengths_histograms"]["train"] == {"1": 1, "2": 2}
