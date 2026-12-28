"""Tests for proto-backed model/training config loading and schema conformance."""

from __future__ import annotations

from pathlib import Path

import pytest
import json

from vg.config import (
    load_data_config,
    load_latent_cache_config,
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vg.config_types import ModelConfig, TrainingConfig
from vg.proto import vg_config_pb2 as pb


def test_load_model_config_from_repo_json() -> None:
    config = load_model_config(Path("configs/model_dit.json"))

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
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"dim": 256, "num_heads": 4}))

    config = load_model_config(path)

    assert config.dim == 256
    assert config.num_heads == 4
    assert config.in_channels == 16
    assert config.latent_frames == 13
    # 实验规则：gradient checkpointing 默认打开
    assert config.grad_checkpoint is True


def test_load_model_config_rejects_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"dim": 384, "bogus_field": 1}))

    with pytest.raises(ValueError, match="bogus_field"):
        load_model_config(path)


def test_load_model_config_rejects_dim_not_divisible_by_heads(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"dim": 385, "num_heads": 6}))

    with pytest.raises(ValueError, match="divisible"):
        load_model_config(path)


def test_load_model_config_parses_n_kv_head(tmp_path: Path) -> None:
    config = load_model_config(Path("configs/model_dit_d768_h12_kv6.json"))
    assert config.dim == 768
    assert config.num_heads == 12
    assert config.n_kv_head == 6
    assert config.num_layers == 12
    # 缺省（旧配置）为 None
    assert load_model_config(Path("configs/model_dit.json")).n_kv_head is None

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"num_heads": 12, "n_kv_head": 5}))
    with pytest.raises(ValueError, match="n_kv_head"):
        load_model_config(bad)


def test_load_model_config_parses_t_total(tmp_path: Path) -> None:
    config = load_model_config(Path("configs/model_dit_d768_h12_kv6_t50.json"))
    assert config.t_total == 50
    assert config.grad_checkpoint is True
    # 缺省 t_total = 25
    assert load_model_config(Path("configs/model_dit.json")).t_total == 25

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"t_total": 0}))
    with pytest.raises(ValueError, match="t_total"):
        load_model_config(bad)


def test_load_training_config_from_repo_json() -> None:
    config = load_training_config(Path("configs/train_dit.json"))

    assert isinstance(config, TrainingConfig)
    assert config.run_name == "dit_flow"
    assert config.output_dir == Path("outputs/dit_flow")
    assert config.data_dir == Path("data/latents/ucf101_51va")
    assert config.model_config == Path("configs/model_dit.json")
    assert config.batch_size == 16
    assert config.learning_rate == pytest.approx(3e-4)
    assert config.lr_schedule == "cosine"
    assert config.precision == "bf16"
    assert config.prompt_dropout == 0.1
    assert config.resume_from is None


def test_load_training_config_applies_defaults(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"run_name": "smoke"}))

    config = load_training_config(path)

    assert config.run_name == "smoke"
    assert config.batch_size == 16
    assert config.precision == "bf16"
    assert config.lr_schedule == "cosine"
    assert config.eta_min == 0.0
    assert config.eval_every == 0
    assert config.test_loss_every == 0
    assert config.test_loss_samples == 0
    assert config.resume_from is None


def test_load_training_config_parses_optional_eta_min(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"learning_rate": 3e-4, "eta_min": 1e-5}))

    config = load_training_config(path)

    assert config.eta_min == pytest.approx(1e-5)


def test_load_training_config_rejects_eta_min_above_lr(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"learning_rate": 3e-4, "eta_min": 1e-3}))

    with pytest.raises(ValueError, match="eta_min"):
        load_training_config(path)


def test_load_training_config_parses_eval_every(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"eval_every": 2000}))
    assert load_training_config(path).eval_every == 2000

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"eval_every": -1}))
    with pytest.raises(ValueError, match="eval_every"):
        load_training_config(bad)


def test_load_training_config_parses_test_loss_fields(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"test_loss_every": 100, "test_loss_samples": 256}))
    config = load_training_config(path)
    assert config.test_loss_every == 100
    assert config.test_loss_samples == 256

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"test_loss_every": -1}))
    with pytest.raises(ValueError, match="test_loss_every"):
        load_training_config(bad)
    bad.write_text(json.dumps({"test_loss_samples": -1}))
    with pytest.raises(ValueError, match="test_loss_samples"):
        load_training_config(bad)


def test_load_training_config_parses_optional_resume_path(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"resume_from": "outputs/dit_flow/step_1000.pt"}))

    config = load_training_config(path)

    assert config.resume_from == Path("outputs/dit_flow/step_1000.pt")


def test_load_training_config_rejects_bad_precision(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"precision": "int8"}))

    with pytest.raises(ValueError, match="precision"):
        load_training_config(path)


def test_load_training_config_rejects_bad_schedule(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"lr_schedule": "exp"}))

    with pytest.raises(ValueError, match="lr_schedule"):
        load_training_config(path)


def test_load_training_config_rejects_prompt_dropout_out_of_range(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"prompt_dropout": 1.5}))

    with pytest.raises(ValueError, match="prompt_dropout"):
        load_training_config(path)


def test_repo_configs_validate_against_proto_schema() -> None:
    load_data_config(Path("configs/data_ucf101_51va.json"))
    load_wan_vae_config(Path("configs/wan_vae.json"))
    load_latent_cache_config(Path("configs/latent_cache.json"))
    load_model_config(Path("configs/model_dit.json"))
    load_training_config(Path("configs/train_dit.json"))


def test_proto_messages_expose_fields_used_by_json() -> None:
    # Schema contract: JSON keys must match generated protobuf descriptors.
    assert pb.ModelConfig.DESCRIPTOR.fields_by_name["dim"].type == 5  # int32
    assert pb.TrainingConfig.DESCRIPTOR.fields_by_name["learning_rate"].type == 1  # double
    assert pb.TrainingConfig.DESCRIPTOR.fields_by_name["precision"].enum_type is not None
    assert pb.LatentCacheConfig.DESCRIPTOR.fields_by_name["vae"].message_type.name == "WanVaeConfig"
