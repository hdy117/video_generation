"""Tests for proto-backed model/training config loading and schema conformance."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vidgen.config import (
    load_data_config,
    load_latent_cache_config,
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vidgen.config_types import ModelConfig, TrainingConfig
from vidgen.proto import vidgen_config_pb2 as pb


def test_load_model_config_from_repo_yaml() -> None:
    config = load_model_config(Path("configs/model_dit.yaml"))

    assert isinstance(config, ModelConfig)
    assert config.in_channels == 16
    assert (config.patch_size_t, config.patch_size_h, config.patch_size_w) == (1, 2, 2)
    assert config.dim == 384
    assert config.num_layers == 12
    assert config.num_heads == 6
    assert (config.latent_frames, config.latent_height, config.latent_width) == (13, 15, 20)
    assert config.pad_to_patch_multiple is True
    assert (config.text_dim, config.text_max_length) == (512, 77)


def test_load_model_config_applies_defaults(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"dim": 256, "num_heads": 4}))

    config = load_model_config(path)

    assert config.dim == 256
    assert config.num_heads == 4
    assert config.in_channels == 16
    assert config.latent_frames == 13


def test_load_model_config_rejects_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"dim": 384, "bogus_field": 1}))

    with pytest.raises(ValueError, match="bogus_field"):
        load_model_config(path)


def test_load_model_config_rejects_dim_not_divisible_by_heads(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"dim": 385, "num_heads": 6}))

    with pytest.raises(ValueError, match="divisible"):
        load_model_config(path)


def test_load_training_config_from_repo_yaml() -> None:
    config = load_training_config(Path("configs/train_dit.yaml"))

    assert isinstance(config, TrainingConfig)
    assert config.run_name == "dit_flow"
    assert config.output_dir == Path("outputs/dit_flow")
    assert config.data_dir == Path("data/latents/ucf101_51va")
    assert config.model_config == Path("configs/model_dit.yaml")
    assert config.batch_size == 16
    assert config.learning_rate == pytest.approx(3e-4)
    assert config.lr_schedule == "cosine"
    assert config.precision == "bf16"
    assert config.prompt_dropout == 0.1
    assert config.resume_from is None


def test_load_training_config_applies_defaults(tmp_path: Path) -> None:
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump({"run_name": "smoke"}))

    config = load_training_config(path)

    assert config.run_name == "smoke"
    assert config.batch_size == 16
    assert config.precision == "bf16"
    assert config.lr_schedule == "cosine"
    assert config.resume_from is None


def test_load_training_config_parses_optional_resume_path(tmp_path: Path) -> None:
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump({"resume_from": "outputs/dit_flow/step_1000.pt"}))

    config = load_training_config(path)

    assert config.resume_from == Path("outputs/dit_flow/step_1000.pt")


def test_load_training_config_rejects_bad_precision(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"precision": "int8"}))

    with pytest.raises(ValueError, match="precision"):
        load_training_config(path)


def test_load_training_config_rejects_bad_schedule(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"lr_schedule": "exp"}))

    with pytest.raises(ValueError, match="lr_schedule"):
        load_training_config(path)


def test_load_training_config_rejects_prompt_dropout_out_of_range(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"prompt_dropout": 1.5}))

    with pytest.raises(ValueError, match="prompt_dropout"):
        load_training_config(path)


def test_repo_configs_validate_against_proto_schema() -> None:
    load_data_config(Path("configs/data_ucf101_51va.yaml"))
    load_wan_vae_config(Path("configs/wan_vae.yaml"))
    load_latent_cache_config(Path("configs/latent_cache.yaml"))
    load_model_config(Path("configs/model_dit.yaml"))
    load_training_config(Path("configs/train_dit.yaml"))


def test_proto_messages_expose_fields_used_by_yaml() -> None:
    # Schema contract: YAML keys must match generated protobuf descriptors.
    assert pb.ModelConfig.DESCRIPTOR.fields_by_name["dim"].type == 5  # int32
    assert pb.TrainingConfig.DESCRIPTOR.fields_by_name["learning_rate"].type == 1  # double
    assert pb.TrainingConfig.DESCRIPTOR.fields_by_name["precision"].enum_type is not None
    assert pb.LatentCacheConfig.DESCRIPTOR.fields_by_name["vae"].message_type.name == "WanVaeConfig"
