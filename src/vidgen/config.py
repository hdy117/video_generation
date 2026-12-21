"""Load YAML configs, validated against the protobuf schema in proto/."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from google.protobuf import json_format
from google.protobuf.message import Message

from vidgen.config_types import (
    ClipTextConfig,
    DataConfig,
    DatasetConfig,
    LatentCacheConfig,
    ModelConfig,
    PreprocessConfig,
    TrainingConfig,
    WanVaeConfig,
)
from vidgen.proto import vidgen_config_pb2 as pb

_T = TypeVar("_T", bound=Message)


def _parse(path: Path, message_cls: type[_T]) -> _T:
    """YAML -> dict -> protobuf; rejects unknown fields, wrong types, bad enums."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    message = message_cls()
    try:
        json_format.ParseDict(raw, message, ignore_unknown_fields=False)
    except json_format.ParseError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return message


def _require_str(message: Message, field: str, path: Path) -> str:
    value = getattr(message, field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: '{field}' must be a non-empty string")
    return value


def _dtype_name(message: Message, field: str, path: Path) -> str:
    if not message.HasField(field):
        raise ValueError(f"{path}: '{field}' is required")
    value = getattr(message, field)
    if value == 0:
        raise ValueError(f"{path}: '{field}' must be float32/float16/bfloat16")
    return pb.DType.Name(value)


def _wan_vae(message: pb.WanVaeConfig, path: Path) -> WanVaeConfig:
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
    return ClipTextConfig(
        model_dir=Path(_require_str(message, "model_dir", path)),
        max_length=message.max_length if message.HasField("max_length") else 77,
        device=message.device if message.HasField("device") else "cuda",
        dtype=_dtype_name(message, "dtype", path)
        if message.HasField("dtype")
        else "bfloat16",
    )


def load_data_config(path: Path) -> DataConfig:
    """Parse the data YAML into dataclasses; reject missing sections early."""
    message = _parse(path, pb.DataConfig)
    if not message.HasField("dataset"):
        raise ValueError(f"{path}: missing 'dataset' section")
    if not message.HasField("preprocess"):
        raise ValueError(f"{path}: missing 'preprocess' section")
    d, p = message.dataset, message.preprocess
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
    """Parse the Wan2.1 VAE YAML into a dataclass; reject bad fields early."""
    return _wan_vae(_parse(path, pb.WanVaeConfig), path)


def load_clip_text_config(path: Path) -> ClipTextConfig:
    """Parse the CLIP text YAML into a dataclass; reject bad fields early."""
    return _clip_text(_parse(path, pb.ClipTextConfig), path)


def load_latent_cache_config(path: Path) -> LatentCacheConfig:
    """Parse the latent cache YAML with nested vae/text sections."""
    message = _parse(path, pb.LatentCacheConfig)
    if not message.HasField("vae"):
        raise ValueError(f"{path}: missing 'vae' section")
    if not message.HasField("text"):
        raise ValueError(f"{path}: missing 'text' section")
    save_dtype = (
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
    """Parse the DiT model YAML into a ModelConfig."""
    message = _parse(path, pb.ModelConfig)
    defaults = ModelConfig()
    fields = (
        "in_channels", "patch_size_t", "patch_size_h", "patch_size_w",
        "dim", "num_layers", "num_heads", "mlp_ratio", "dropout",
        "latent_frames", "latent_height", "latent_width",
        "pad_to_patch_multiple", "text_dim", "text_max_length",
    )
    kwargs = {
        name: getattr(message, name) if message.HasField(name) else getattr(defaults, name)
        for name in fields
    }
    return ModelConfig(**kwargs)


def load_training_config(path: Path) -> TrainingConfig:
    """Parse the DiT training YAML into a TrainingConfig."""
    message = _parse(path, pb.TrainingConfig)
    defaults = TrainingConfig()
    scalar_fields = (
        "run_name", "seed", "batch_size", "steps", "learning_rate",
        "beta1", "beta2", "weight_decay", "warmup_steps",
        "grad_clip", "ema_decay", "checkpoint_every", "sample_every",
        "prompt_dropout", "device",
    )
    kwargs: dict[str, object] = {
        name: getattr(message, name) if message.HasField(name) else getattr(defaults, name)
        for name in scalar_fields
    }
    for path_field in ("output_dir", "data_dir", "model_config", "resume_from"):
        if message.HasField(path_field):
            kwargs[path_field] = Path(getattr(message, path_field))
        else:
            kwargs[path_field] = getattr(defaults, path_field)
    if message.HasField("lr_schedule"):
        kwargs["lr_schedule"] = pb.LRSchedule.Name(message.lr_schedule)
    else:
        kwargs["lr_schedule"] = defaults.lr_schedule
    if message.HasField("precision"):
        kwargs["precision"] = pb.Precision.Name(message.precision)
    else:
        kwargs["precision"] = defaults.precision
    return TrainingConfig(**kwargs)  # type: ignore[arg-type]
