"""Tests for the frozen CLIP text encoder and its config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from transformers import CLIPTextConfig as HFClipTextConfig
from transformers import CLIPTextModel, CLIPTokenizer
from transformers import logging as hf_logging

from vidgen.config import ClipTextConfig, load_clip_text_config
from vidgen.factory import build_clip_text_encoder
from vidgen.models.clip_text_encoder import ClipTextEncoder, EncodedText

hf_logging.set_verbosity_error()

MAX_LENGTH = 16
HIDDEN_DIM = 16


@pytest.fixture(scope="module")
def tiny_clip_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny randomly initialized CLIP text tower + tokenizer on disk."""
    directory = tmp_path_factory.mktemp("tiny_clip")
    tokens = ["<|startoftext|>", "<|endoftext|>"]
    for char in "abcdefghijklmnopqrstuvwxyz":
        tokens.extend([char, f"{char}</w>"])
    vocab = {token: index for index, token in enumerate(tokens)}
    (directory / "vocab.json").write_text(json.dumps(vocab))
    (directory / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(
        vocab_file=str(directory / "vocab.json"),
        merges_file=str(directory / "merges.txt"),
    )
    tokenizer.save_pretrained(str(directory))

    config = HFClipTextConfig(
        vocab_size=len(vocab),
        hidden_size=HIDDEN_DIM,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=MAX_LENGTH,
        bos_token_id=0,
        eos_token_id=1,
    )
    model = CLIPTextModel(config)
    model.save_pretrained(str(directory))
    return directory


@pytest.fixture(scope="module")
def encoder(tiny_clip_dir: Path) -> ClipTextEncoder:
    torch.manual_seed(0)
    return ClipTextEncoder(
        tiny_clip_dir, device="cpu", dtype=torch.float32, max_length=MAX_LENGTH
    )


def test_load_clip_text_config_builds_dataclass(tmp_path: Path) -> None:
    config_path = tmp_path / "clip.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model_dir": "ckpt/clip-vit-base-patch32",
                "max_length": 77,
                "device": "cuda",
                "dtype": "bfloat16",
            }
        )
    )

    config = load_clip_text_config(config_path)

    assert isinstance(config, ClipTextConfig)
    assert config.model_dir == Path("ckpt/clip-vit-base-patch32")
    assert config.max_length == 77
    assert config.device == "cuda"
    assert config.dtype == "bfloat16"


def test_load_clip_text_config_applies_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "clip.yaml"
    config_path.write_text(yaml.safe_dump({"model_dir": "ckpt/clip"}))

    config = load_clip_text_config(config_path)

    assert config.max_length == 77
    assert config.device == "cuda"
    assert config.dtype == "bfloat16"


def test_load_clip_text_config_rejects_missing_model_dir(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump({"max_length": 77}))

    with pytest.raises(ValueError, match="model_dir"):
        load_clip_text_config(config_path)


def test_load_clip_text_config_rejects_bad_max_length(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        yaml.safe_dump({"model_dir": "ckpt/clip", "max_length": 0})
    )

    with pytest.raises(ValueError, match="max_length"):
        load_clip_text_config(config_path)


def test_load_clip_text_config_rejects_unknown_dtype(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        yaml.safe_dump({"model_dir": "ckpt/clip", "dtype": "int8"})
    )

    with pytest.raises(ValueError, match="dtype"):
        load_clip_text_config(config_path)


def test_encode_output_shapes(encoder: ClipTextEncoder) -> None:
    encoded = encoder.encode(["a person playing the cello", "a video"])

    assert isinstance(encoded, EncodedText)
    assert encoded.embeddings.shape == (2, MAX_LENGTH, HIDDEN_DIM)
    assert encoded.embeddings.dtype == torch.float32
    assert encoded.attention_mask.shape == (2, MAX_LENGTH)
    assert encoded.attention_mask.dtype == torch.bool
    # Tiny char-level tokenizer: "a video" -> BOS + 6 chars + EOS = 8 tokens.
    assert encoded.attention_mask.sum(dim=1).tolist() == [MAX_LENGTH, 8]


def test_encode_accepts_empty_unconditional_prompt(
    encoder: ClipTextEncoder,
) -> None:
    encoded = encoder.encode([""])

    # CLIP wraps the empty prompt as [BOS, EOS] -> exactly two valid tokens.
    assert encoded.embeddings.shape == (1, MAX_LENGTH, HIDDEN_DIM)
    assert encoded.attention_mask.sum().item() == 2
    assert torch.isfinite(encoded.embeddings).all()


def test_encode_truncates_long_prompts(encoder: ClipTextEncoder) -> None:
    long_prompt = " ".join(["playing"] * 100)

    encoded = encoder.encode([long_prompt])

    assert encoded.embeddings.shape == (1, MAX_LENGTH, HIDDEN_DIM)
    assert encoded.attention_mask.sum().item() == MAX_LENGTH


def test_encode_rejects_empty_prompt_list(encoder: ClipTextEncoder) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        encoder.encode([])


def test_encode_rejects_non_string_prompt(encoder: ClipTextEncoder) -> None:
    with pytest.raises(ValueError, match="str"):
        encoder.encode(["ok", 3])  # type: ignore[list-item]


def test_model_parameters_are_frozen(encoder: ClipTextEncoder) -> None:
    assert all(not p.requires_grad for p in encoder.model.parameters())


def test_hidden_dim_and_max_length_properties(
    encoder: ClipTextEncoder,
) -> None:
    assert encoder.hidden_dim == HIDDEN_DIM
    assert encoder.max_length == MAX_LENGTH


def test_factory_builds_encoder_from_config(tiny_clip_dir: Path) -> None:
    config = ClipTextConfig(
        model_dir=tiny_clip_dir, device="cpu", dtype="float32", max_length=MAX_LENGTH
    )

    built = build_clip_text_encoder(config)

    assert isinstance(built, ClipTextEncoder)
    assert built.hidden_dim == HIDDEN_DIM
    encoded = built.encode(["a person"])
    assert encoded.embeddings.shape == (1, MAX_LENGTH, HIDDEN_DIM)
