"""Tests that repo config JSON files are generated directly from proto messages."""

from __future__ import annotations

import json
from pathlib import Path

from vg.config_proto import json_to_proto, proto_to_json
from vg.proto import vg_config_pb2 as pb
from scripts.gen_configs import CONFIG_BUILDERS, write_configs

EXPECTED_TYPES: dict[str, type] = {
    "data_ucf101_51va": pb.DataConfig,
    "wan_vae": pb.WanVaeConfig,
    "latent_cache": pb.LatentCacheConfig,
    "model_dit": pb.ModelConfig,
    "model_dit_d768_h12_kv6": pb.ModelConfig,
    "model_dit_d768_h12_kv6_t50": pb.ModelConfig,
    "model_dit_d768_h12_kv6_t50_patch1x1": pb.ModelConfig,
    "model_dit_d768_h12_kv6_l31": pb.ModelConfig,
    "model_dit_d768_h12_kv6_t50_l31": pb.ModelConfig,
    "model_dit_d768_h12_kv6_t50_patch1x1_l31": pb.ModelConfig,
    "model_dit_d768_h12_kv6_t50_patch1x1_l21_l31": pb.ModelConfig,
    "train_dit": pb.TrainingConfig,
    "model_dit_smoke": pb.ModelConfig,
    "train_dit_smoke": pb.TrainingConfig,
    "train_dit_overfit": pb.TrainingConfig,
}


def test_config_builders_return_expected_message_types() -> None:
    assert set(CONFIG_BUILDERS) == set(EXPECTED_TYPES)
    for name, message_cls in EXPECTED_TYPES.items():
        assert isinstance(CONFIG_BUILDERS[name](), message_cls)


def test_repo_configs_match_proto_generated_output() -> None:
    for name, builder in CONFIG_BUILDERS.items():
        path = Path("configs") / f"{name}.json"
        assert path.is_file(), f"missing config {path}"
        message = builder()
        on_disk = json_to_proto(path, type(message))
        # Canonical proto JSON is deterministic: disk file == proto output.
        assert proto_to_json(on_disk) == proto_to_json(message)
        assert json.loads(path.read_text()) == json.loads(proto_to_json(message))


def test_script_entrypoint_writes_configs(tmp_path: Path) -> None:
    write_configs(tmp_path)
    for name, builder in CONFIG_BUILDERS.items():
        out = tmp_path / f"{name}.json"
        assert out.is_file()
        on_disk = json_to_proto(out, type(builder()))
        assert on_disk == builder()
