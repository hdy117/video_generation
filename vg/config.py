"""加载 JSON 配置：先经 proto schema 校验，再转成 frozen dataclass。

流程：``JSON 文件 -> json_to_proto (protobuf 校验) -> dataclass``。
"""

from __future__ import annotations

from pathlib import Path

from google.protobuf.message import Message

from vg.config_proto import (
    json_to_proto,
    proto_to_dict,
    proto_to_json,
    write_proto_json,
)
from vg.config_types import (
    ClipTextConfig,
    DataConfig,
    DatasetConfig,
    LatentCacheConfig,
    ModelConfig,
    PreprocessConfig,
    TrainingConfig,
    WanVaeConfig,
)
from vg.proto import vg_config_pb2 as pb

__all__ = [
    "load_data_config",
    "load_wan_vae_config",
    "load_clip_text_config",
    "load_latent_cache_config",
    "load_model_config",
    "load_training_config",
    "proto_to_dict",
    "proto_to_json",
    "json_to_proto",
    "write_proto_json",
]


def _require_str(message: Message, field: str, path: Path) -> str:
    """读取必填字符串字段；缺失或为空时抛 ValueError。"""
    value: object = getattr(message, field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: '{field}' must be a non-empty string")
    return value


def _dtype_name(message: Message, field: str, path: Path) -> str:
    """读取 proto DType 枚举字段并返回其 YAML/JSON 枚举名（如 'bfloat16'）。"""
    if not message.HasField(field):
        raise ValueError(f"{path}: '{field}' is required")
    value: int = getattr(message, field)
    # 0 是 DTYPE_UNSPECIFIED，视为非法
    if value == 0:
        raise ValueError(f"{path}: '{field}' must be float32/float16/bfloat16")
    return pb.DType.Name(value)


def _wan_vae(message: pb.WanVaeConfig, path: Path) -> WanVaeConfig:
    """把 pb.WanVaeConfig 转成 dataclass；缺省字段使用默认值。"""
    return WanVaeConfig(
        vae_checkpoint=Path(_require_str(message, "vae_checkpoint", path)),
        vae_module_path=Path(_require_str(message, "vae_module_path", path)),
        z_dim=message.z_dim if message.HasField("z_dim") else 16,
        device=message.device if message.HasField("device") else "cuda",
        dtype=_dtype_name(message, "dtype", path)
        if message.HasField("dtype")
        else "bfloat16",
    )


def _clip_text(message: pb.ClipTextConfig, path: Path) -> ClipTextConfig:
    """把 pb.ClipTextConfig 转成 dataclass；缺省字段使用默认值。"""
    return ClipTextConfig(
        model_dir=Path(_require_str(message, "model_dir", path)),
        max_length=message.max_length if message.HasField("max_length") else 77,
        device=message.device if message.HasField("device") else "cuda",
        dtype=_dtype_name(message, "dtype", path)
        if message.HasField("dtype")
        else "bfloat16",
    )


def load_data_config(path: Path) -> DataConfig:
    """解析 data 配置 JSON；缺少 dataset / preprocess 段时提前报错。"""
    message: pb.DataConfig = json_to_proto(path, pb.DataConfig)
    if not message.HasField("dataset"):
        raise ValueError(f"{path}: missing 'dataset' section")
    if not message.HasField("preprocess"):
        raise ValueError(f"{path}: missing 'preprocess' section")
    d: pb.DatasetConfig = message.dataset
    p: pb.PreprocessConfig = message.preprocess
    dataset = DatasetConfig(
        repo_id=_require_str(d, "repo_id", path),
        raw_dir=Path(_require_str(d, "raw_dir", path)),
        allow_patterns=tuple(d.allow_patterns) or ("data/*.parquet",),
    )
    preprocess = PreprocessConfig(
        output_dir=Path(_require_str(p, "output_dir", path)),
        target_fps=p.target_fps if p.HasField("target_fps") else 10.0,
        num_frames=p.num_frames if p.HasField("num_frames") else 50,
        frame_width=p.frame_width if p.HasField("frame_width") else 160,
        frame_height=p.frame_height if p.HasField("frame_height") else 120,
        prefer_min_duration_s=(
            p.prefer_min_duration_s
            if p.HasField("prefer_min_duration_s")
            else 5.0
        ),
        seed=p.seed if p.HasField("seed") else 0,
        batch_size=p.batch_size if p.HasField("batch_size") else 64,
        preview_clips=p.preview_clips if p.HasField("preview_clips") else 8,
        save_clip_files=(
            p.save_clip_files if p.HasField("save_clip_files") else True
        ),
    )
    return DataConfig(dataset=dataset, preprocess=preprocess)


def load_wan_vae_config(path: Path) -> WanVaeConfig:
    """解析 Wan2.1 VAE 配置 JSON 为 WanVaeConfig。"""
    return _wan_vae(json_to_proto(path, pb.WanVaeConfig), path)


def load_clip_text_config(path: Path) -> ClipTextConfig:
    """解析 CLIP 文本编码器配置 JSON 为 ClipTextConfig。"""
    return _clip_text(json_to_proto(path, pb.ClipTextConfig), path)


def load_latent_cache_config(path: Path) -> LatentCacheConfig:
    """解析 latent cache 配置 JSON（含嵌套 vae / text 段）。"""
    message: pb.LatentCacheConfig = json_to_proto(path, pb.LatentCacheConfig)
    if not message.HasField("vae"):
        raise ValueError(f"{path}: missing 'vae' section")
    if not message.HasField("text"):
        raise ValueError(f"{path}: missing 'text' section")
    save_dtype: str = (
        _dtype_name(message, "save_dtype", path)
        if message.HasField("save_dtype")
        else "float16"
    )
    return LatentCacheConfig(
        source_dir=Path(_require_str(message, "source_dir", path)),
        output_dir=Path(_require_str(message, "output_dir", path)),
        vae=_wan_vae(message.vae, path),
        text=_clip_text(message.text, path),
        splits=tuple(message.splits) or ("train", "test"),
        encode_frames=(
            message.encode_frames if message.HasField("encode_frames") else 49
        ),
        batch_size=message.batch_size if message.HasField("batch_size") else 8,
        save_dtype=save_dtype,
    )


def load_model_config(path: Path) -> ModelConfig:
    """解析 DiT 模型配置 JSON 为 ModelConfig（未填字段取 dataclass 默认值）。"""
    message: pb.ModelConfig = json_to_proto(path, pb.ModelConfig)
    defaults: ModelConfig = ModelConfig()
    # protobuf 的 optional 字段：HasField 判断是否显式设置了值
    fields: tuple[str, ...] = (
        "in_channels", "patch_size_t", "patch_size_h", "patch_size_w",
        "dim", "num_layers", "num_heads", "mlp_ratio", "dropout",
        "latent_frames", "latent_height", "latent_width",
        "pad_to_patch_multiple", "text_dim", "text_max_length", "n_kv_head",
        "grad_checkpoint", "t_total",
    )
    kwargs: dict[str, object] = {
        name: getattr(message, name) if message.HasField(name) else getattr(defaults, name)
        for name in fields
    }
    return ModelConfig(**kwargs)  # type: ignore[arg-type]


def load_training_config(path: Path) -> TrainingConfig:
    """解析 DiT 训练配置 JSON 为 TrainingConfig（未填字段取默认值）。"""
    message: pb.TrainingConfig = json_to_proto(path, pb.TrainingConfig)
    defaults: TrainingConfig = TrainingConfig()
    # 标量字段名列表：显式设置则取 JSON 值，否则取默认值
    scalar_fields: tuple[str, ...] = (
        "run_name", "seed", "batch_size", "steps", "learning_rate",
        "beta1", "beta2", "weight_decay", "warmup_steps", "eta_min",
        "grad_clip", "ema_decay", "checkpoint_every", "sample_every",
        "eval_every", "test_loss_every", "test_loss_samples",
        "prompt_dropout", "device",
    )
    kwargs: dict[str, object] = {
        name: getattr(message, name) if message.HasField(name) else getattr(defaults, name)
        for name in scalar_fields
    }
    # 路径字段：proto 中是 string，转成 Path
    for path_field in ("output_dir", "data_dir", "model_config", "resume_from"):
        if message.HasField(path_field):
            kwargs[path_field] = Path(getattr(message, path_field))
        else:
            kwargs[path_field] = getattr(defaults, path_field)
    # 枚举字段：转回枚举名字符串（如 'cosine'）
    if message.HasField("lr_schedule"):
        kwargs["lr_schedule"] = pb.LRSchedule.Name(message.lr_schedule)
    else:
        kwargs["lr_schedule"] = defaults.lr_schedule
    if message.HasField("precision"):
        kwargs["precision"] = pb.Precision.Name(message.precision)
    else:
        kwargs["precision"] = defaults.precision
    return TrainingConfig(**kwargs)  # type: ignore[arg-type]
