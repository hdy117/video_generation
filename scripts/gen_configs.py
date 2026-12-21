#!/usr/bin/env python
"""Generate every JSON config under configs/ directly from proto messages.

Usage:
    PYTHONPATH=. python scripts/gen_configs.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from google.protobuf.message import Message

from videogen.config_proto import write_proto_json
from videogen.proto import videogen_config_pb2 as pb

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"


def _data_ucf101_51va() -> pb.DataConfig:
    message = pb.DataConfig()
    message.dataset.repo_id = "MTEB/UCF101-51VA"
    message.dataset.raw_dir = "data/raw/ucf101_51va"
    message.dataset.allow_patterns.append("data/*.parquet")
    message.preprocess.output_dir = "data/processed/ucf101_51va"
    message.preprocess.target_fps = 10.0
    message.preprocess.num_frames = 50
    message.preprocess.frame_width = 160
    message.preprocess.frame_height = 120
    message.preprocess.prefer_min_duration_s = 5.0
    message.preprocess.seed = 0
    message.preprocess.batch_size = 64
    message.preprocess.preview_clips = 8
    message.preprocess.save_clip_files = True
    return message


def _wan_vae() -> pb.WanVaeConfig:
    message = pb.WanVaeConfig()
    message.vae_checkpoint = "vae/wan2.1/ckpt/Wan2.1_VAE.pth"
    message.vae_module_path = "vae/wan2.1/wan/modules/vae.py"
    message.z_dim = 16
    message.device = "cuda"
    message.dtype = pb.bfloat16
    return message


def _latent_cache() -> pb.LatentCacheConfig:
    message = pb.LatentCacheConfig()
    message.source_dir = "data/processed/ucf101_51va"
    message.output_dir = "data/latents/ucf101_51va"
    message.splits.extend(["train", "test"])
    message.encode_frames = 49
    message.batch_size = 8
    message.save_dtype = pb.float16
    vae = message.vae
    vae.vae_checkpoint = "vae/wan2.1/ckpt/Wan2.1_VAE.pth"
    vae.vae_module_path = "vae/wan2.1/wan/modules/vae.py"
    vae.z_dim = 16
    vae.device = "cuda"
    vae.dtype = pb.bfloat16
    text = message.text
    text.model_dir = "ckpt/clip-vit-base-patch32"
    text.max_length = 77
    text.device = "cuda"
    text.dtype = pb.bfloat16
    return message


def _model_dit() -> pb.ModelConfig:
    message = pb.ModelConfig()
    message.in_channels = 16
    message.patch_size_t = 1
    message.patch_size_h = 2
    message.patch_size_w = 2
    message.dim = 384
    message.num_layers = 12
    message.num_heads = 6
    message.mlp_ratio = 4.0
    message.dropout = 0.0
    message.latent_frames = 13
    message.latent_height = 15
    message.latent_width = 20
    message.pad_to_patch_multiple = True
    message.text_dim = 512
    message.text_max_length = 77
    return message


def _train_dit() -> pb.TrainingConfig:
    message = pb.TrainingConfig()
    message.run_name = "dit_flow"
    message.output_dir = "outputs/dit_flow"
    message.data_dir = "data/latents/ucf101_51va"
    message.model_config = "configs/model_dit.json"
    message.seed = 0
    message.batch_size = 16
    message.steps = 60000
    message.learning_rate = 3e-4
    message.beta1 = 0.9
    message.beta2 = 0.95
    message.weight_decay = 0.01
    message.warmup_steps = 2000
    message.lr_schedule = pb.cosine
    message.grad_clip = 1.0
    message.precision = pb.bf16
    message.ema_decay = 0.9999
    message.checkpoint_every = 5000
    message.sample_every = 5000
    message.prompt_dropout = 0.1
    message.device = "cuda"
    return message


CONFIG_BUILDERS: dict[str, Callable[[], Message]] = {
    "data_ucf101_51va": _data_ucf101_51va,
    "wan_vae": _wan_vae,
    "latent_cache": _latent_cache,
    "model_dit": _model_dit,
    "train_dit": _train_dit,
}


def write_configs(directory: Path | None = None) -> None:
    """Serialize each proto builder into configs/{name}.json."""
    target_dir = Path(directory) if directory is not None else CONFIGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, builder in CONFIG_BUILDERS.items():
        write_proto_json(builder(), target_dir / f"{name}.json")


def main() -> None:
    write_configs()
    print(f"wrote {len(CONFIG_BUILDERS)} configs to {CONFIGS_DIR}")


if __name__ == "__main__":
    main()
