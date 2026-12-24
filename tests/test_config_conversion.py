"""Tests for JSON <-> protobuf conversion helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vg.config_proto import (
    json_to_proto,
    proto_to_dict,
    proto_to_json,
    write_proto_json,
)
from vg.proto import vg_config_pb2 as pb

REPO_CONFIGS: tuple[tuple[Path, type], ...] = (
    (Path("configs/data_ucf101_51va.json"), pb.DataConfig),
    (Path("configs/wan_vae.json"), pb.WanVaeConfig),
    (Path("configs/latent_cache.json"), pb.LatentCacheConfig),
    (Path("configs/model_dit.json"), pb.ModelConfig),
    (Path("configs/train_dit.json"), pb.TrainingConfig),
    (Path("configs/model_dit_smoke.json"), pb.ModelConfig),
    (Path("configs/train_dit_smoke.json"), pb.TrainingConfig),
    (Path("configs/train_dit_overfit.json"), pb.TrainingConfig),
)


def test_json_to_proto_rejects_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"dim": 256, "bogus": 1}))

    with pytest.raises(ValueError, match="bogus"):
        json_to_proto(path, pb.ModelConfig)


def test_json_to_proto_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"run_name": "a", "run_name": "b"}')

    with pytest.raises(ValueError, match="invalid JSON"):
        json_to_proto(path, pb.TrainingConfig)


def test_json_to_proto_rejects_non_object_root(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[1, 2]")

    with pytest.raises(ValueError, match="JSON object"):
        json_to_proto(path, pb.ModelConfig)


def test_proto_to_json_round_trips_repo_configs(tmp_path: Path) -> None:
    for path, message_cls in REPO_CONFIGS:
        message = json_to_proto(path, message_cls)
        roundtrip_path = tmp_path / f"{path.stem}_roundtrip.json"
        roundtrip_path.write_text(proto_to_json(message))

        again = json_to_proto(roundtrip_path, message_cls)

        assert proto_to_dict(again) == proto_to_dict(message)


def test_proto_to_json_keeps_nested_and_repeated_fields() -> None:
    path = Path("configs/latent_cache.json")
    message = json_to_proto(path, pb.LatentCacheConfig)

    dumped = json.loads(proto_to_json(message))

    assert dumped["source_dir"] == "data/processed/ucf101_51va"
    assert dumped["splits"] == ["train", "test"]
    assert dumped["save_dtype"] == "float16"
    assert dumped["vae"]["dtype"] == "bfloat16"
    assert dumped["text"]["max_length"] == 77


def test_write_proto_json_writes_parseable_file(tmp_path: Path) -> None:
    message = pb.TrainingConfig(run_name="smoke", batch_size=8)
    out = tmp_path / "train.json"

    write_proto_json(message, out)

    payload = json.loads(out.read_text())
    assert payload["run_name"] == "smoke"
    assert payload["batch_size"] == 8
    again = json_to_proto(out, pb.TrainingConfig)
    assert proto_to_dict(again) == proto_to_dict(message)


def test_enum_fields_survive_round_trip() -> None:
    message = pb.TrainingConfig(precision=pb.bf16, lr_schedule=pb.cosine)

    payload = json.loads(proto_to_json(message))

    assert payload["precision"] == "bf16"
    assert payload["lr_schedule"] == "cosine"


def test_message_to_dict_uses_original_field_names() -> None:
    message = pb.ModelConfig(dim=384, num_heads=6)

    payload = proto_to_dict(message)

    assert payload == {"dim": 384, "num_heads": 6}
