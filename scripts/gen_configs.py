#!/usr/bin/env python
"""直接由 protobuf 消息（proto/vg_config.proto）生成 configs/ 下的全部 JSON 配置。

不要手改 configs/*.json：改这里（或改 .proto 后跑 scripts/gen_proto.py），再执行:

    PYTHONPATH=. python scripts/gen_configs.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from google.protobuf.message import Message

from vg.config_proto import write_proto_json
from vg.proto import vg_config_pb2 as pb

# 仓库根与 configs 目录（测试可 monkeypatch CONFIGS_DIR）
ROOT: Path = Path(__file__).resolve().parents[1]
CONFIGS_DIR: Path = ROOT / "configs"


def _data_ucf101_51va() -> pb.DataConfig:
    """数据下载与预处理配置（dataset + preprocess 两段）。"""
    message: pb.DataConfig = pb.DataConfig()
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
    """frozen Wan2.1 VAE adapter 配置（Wan-VAE: 4×8×8，16 通道）。"""
    message: pb.WanVaeConfig = pb.WanVaeConfig()
    message.vae_checkpoint = "vae/wan2.1/ckpt/Wan2.1_VAE.pth"
    message.vae_module_path = "vae/wan2.1/wan/modules/vae.py"
    message.z_dim = 16
    message.device = "cuda"
    message.dtype = pb.bfloat16
    return message


def _latent_cache() -> pb.LatentCacheConfig:
    """离线 latent + 文本 embedding 缓存配置（encode_frames=49 满足 T=4k+1）。"""
    message: pb.LatentCacheConfig = pb.LatentCacheConfig()
    message.source_dir = "data/processed/ucf101_51va"
    message.output_dir = "data/latents/ucf101_51va"
    message.splits.extend(["train", "test"])
    message.encode_frames = 49
    message.batch_size = 8
    message.save_dtype = pb.float16
    # 嵌套的 vae / text 子配置
    vae: pb.WanVaeConfig = message.vae
    vae.vae_checkpoint = "vae/wan2.1/ckpt/Wan2.1_VAE.pth"
    vae.vae_module_path = "vae/wan2.1/wan/modules/vae.py"
    vae.z_dim = 16
    vae.device = "cuda"
    vae.dtype = pb.bfloat16
    text: pb.ClipTextConfig = message.text
    text.model_dir = "ckpt/clip-vit-base-patch32"
    text.max_length = 77
    text.device = "cuda"
    text.dtype = pb.bfloat16
    return message


def _model_dit() -> pb.ModelConfig:
    """DiT 模型配置：latent [16,13,15,20] -> 1×2×2 patch -> 1,040 tokens。"""
    message: pb.ModelConfig = pb.ModelConfig()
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
    # 实验规则：gradient checkpointing 默认打开
    message.grad_checkpoint = True
    return message


def _model_dit_d768_h12_kv6() -> pb.ModelConfig:
    """DiTCustom 大模型配置：dim=768, 12 layers, 12 heads, GQA n_kv_head=6。"""
    message: pb.ModelConfig = pb.ModelConfig()
    message.in_channels = 16
    message.patch_size_t = 1
    message.patch_size_h = 2
    message.patch_size_w = 2
    message.dim = 768
    message.num_layers = 12
    message.num_heads = 12
    message.n_kv_head = 6
    # d768/12 层 bs32 显存 >16GB，逐 block gradient checkpointing 省显存
    message.grad_checkpoint = True
    message.mlp_ratio = 4.0
    message.dropout = 0.0
    message.latent_frames = 13
    message.latent_height = 15
    message.latent_width = 20
    message.pad_to_patch_multiple = True
    message.text_dim = 512
    message.text_max_length = 77
    return message


def _model_dit_d768_h12_kv6_t50() -> pb.ModelConfig:
    """同 d768_h12_kv6，但 T_total=50（时间步离散 embedding 桶数 25→50）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6()
    message.t_total = 50
    return message


def _model_dit_d768_h12_kv6_t50_patch1x1() -> pb.ModelConfig:
    """同 d768_h12_kv6_t50，但 patch=1×1×1（不做空间 1/4 下采样，tokens=3900）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6_t50()
    message.patch_size_h = 1
    message.patch_size_w = 1
    return message


def _model_dit_d768_h12_kv6_l31() -> pb.ModelConfig:
    """d768_h12_kv6，但 latent_frames=31（对应最长 121 视频帧 = 4*30+1）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6()
    message.latent_frames = 31
    return message


def _model_dit_d768_h12_kv6_t50_l31() -> pb.ModelConfig:
    """d768_h12_kv6_t50，但 latent_frames=31（最长 121 视频帧）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6_t50()
    message.latent_frames = 31
    return message


def _model_dit_d768_h12_kv6_t50_patch1x1_l31() -> pb.ModelConfig:
    """exp_008: d768 h12 kv6 t50，patch 1×1×1，12 层，latent_frames=31（最长 121 帧）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6_t50_patch1x1()
    message.latent_frames = 31
    return message


def _model_dit_d768_h12_kv6_t50_patch1x1_l21_l31() -> pb.ModelConfig:
    """exp_007: d768 h12 kv6 t50，patch 1×1×1，num_layers=21，latent_frames=31（最长 121 帧）。"""
    message: pb.ModelConfig = _model_dit_d768_h12_kv6_t50_patch1x1()
    message.latent_frames = 31
    message.num_layers = 21
    return message


def _train_dit() -> pb.TrainingConfig:
    """DiT flow-matching 训练配置（AdamW / cosine / bf16 / EMA）。"""
    message: pb.TrainingConfig = pb.TrainingConfig()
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


def _model_dit_smoke() -> pb.ModelConfig:
    """DiT smoke 配置：小模型（dim=64, 2 layers, 2 heads），用于跑通训练/评估链路。"""
    message: pb.ModelConfig = pb.ModelConfig()
    message.in_channels = 16
    message.patch_size_t = 1
    message.patch_size_h = 2
    message.patch_size_w = 2
    message.dim = 64
    message.num_layers = 2
    message.num_heads = 2
    message.mlp_ratio = 2.0
    message.dropout = 0.0
    message.latent_frames = 13
    message.latent_height = 15
    message.latent_width = 20
    message.pad_to_patch_multiple = True
    message.text_dim = 512
    message.text_max_length = 77
    message.grad_checkpoint = True
    return message


def _train_dit_smoke() -> pb.TrainingConfig:
    """DiT smoke 训练配置：8 条样本、4 步、小 batch，输出到 outputs/smoke_dit。"""
    message: pb.TrainingConfig = pb.TrainingConfig()
    message.run_name = "smoke_dit"
    message.output_dir = "outputs/smoke_dit"
    message.data_dir = "data/latents/ucf101_51va"
    message.model_config = "configs/model_dit_smoke.json"
    message.seed = 0
    message.batch_size = 2
    message.steps = 4
    message.learning_rate = 3e-4
    message.beta1 = 0.9
    message.beta2 = 0.95
    message.weight_decay = 0.01
    message.warmup_steps = 1
    message.lr_schedule = pb.cosine
    message.grad_clip = 1.0
    message.precision = pb.bf16
    message.ema_decay = 0.99
    message.checkpoint_every = 2
    message.sample_every = 0
    message.prompt_dropout = 0.1
    message.device = "cuda"
    return message


def _train_dit_overfit() -> pb.TrainingConfig:
    """DiT overfit 配置：真实模型 + 前 8 条 clip，2000 步（M4 gate）。"""
    message: pb.TrainingConfig = pb.TrainingConfig()
    message.run_name = "dit_overfit"
    message.output_dir = "outputs/dit_overfit"
    message.data_dir = "data/latents/ucf101_51va"
    message.model_config = "configs/model_dit.json"
    message.seed = 0
    message.batch_size = 8
    message.steps = 2000
    message.learning_rate = 3e-4
    message.beta1 = 0.9
    message.beta2 = 0.95
    message.weight_decay = 0.01
    message.warmup_steps = 100
    message.lr_schedule = pb.cosine
    message.grad_clip = 1.0
    message.precision = pb.bf16
    message.ema_decay = 0.999
    message.checkpoint_every = 500
    message.sample_every = 0
    message.prompt_dropout = 0.1
    message.device = "cuda"
    return message


# 配置名（即 configs/{name}.json）-> proto 消息构造器
CONFIG_BUILDERS: dict[str, Callable[[], Message]] = {
    "data_ucf101_51va": _data_ucf101_51va,
    "wan_vae": _wan_vae,
    "latent_cache": _latent_cache,
    "model_dit": _model_dit,
    "model_dit_d768_h12_kv6": _model_dit_d768_h12_kv6,
    "model_dit_d768_h12_kv6_t50": _model_dit_d768_h12_kv6_t50,
    "model_dit_d768_h12_kv6_t50_patch1x1": _model_dit_d768_h12_kv6_t50_patch1x1,
    "model_dit_d768_h12_kv6_l31": _model_dit_d768_h12_kv6_l31,
    "model_dit_d768_h12_kv6_t50_l31": _model_dit_d768_h12_kv6_t50_l31,
    "model_dit_d768_h12_kv6_t50_patch1x1_l31": (
        _model_dit_d768_h12_kv6_t50_patch1x1_l31
    ),
    "model_dit_d768_h12_kv6_t50_patch1x1_l21_l31": (
        _model_dit_d768_h12_kv6_t50_patch1x1_l21_l31
    ),
    "train_dit": _train_dit,
    "model_dit_smoke": _model_dit_smoke,
    "train_dit_smoke": _train_dit_smoke,
    "train_dit_overfit": _train_dit_overfit,
}


def write_configs(directory: Path | None = None) -> None:
    """Serialize each proto builder into configs/{name}.json."""
    target_dir = Path(directory) if directory is not None else CONFIGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, builder in CONFIG_BUILDERS.items():
        write_proto_json(builder(), target_dir / f"{name}.json")


def main() -> None:
    """写出全部配置并打印数量。"""
    write_configs()
    print(f"wrote {len(CONFIG_BUILDERS)} configs to {CONFIGS_DIR}")


if __name__ == "__main__":
    main()
