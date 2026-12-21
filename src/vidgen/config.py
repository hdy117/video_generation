"""Typed configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    repo_id: str
    raw_dir: Path
    allow_patterns: tuple[str, ...] = ("data/*.parquet",)


@dataclass(frozen=True)
class PreprocessConfig:
    output_dir: Path
    target_fps: float = 10.0
    num_frames: int = 50
    frame_width: int = 160
    frame_height: int = 120
    prefer_min_duration_s: float = 5.0
    seed: int = 0
    batch_size: int = 64
    preview_clips: int = 8
    save_clip_files: bool = True


@dataclass(frozen=True)
class DataConfig:
    dataset: DatasetConfig
    preprocess: PreprocessConfig = field(
        default_factory=lambda: PreprocessConfig(Path("data/processed"))
    )


@dataclass(frozen=True)
class WanVaeConfig:
    """Configuration for the frozen Wan2.1 VAE adapter.

    video: [B, 3, T, H, W] -> latent: [B, 16, (T-1)//4+1, H/8, W/8]
    """

    vae_checkpoint: Path
    vae_module_path: Path
    z_dim: int = 16
    device: str = "cuda"
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.z_dim <= 0:
            raise ValueError(f"z_dim must be positive, got {self.z_dim}")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError(
                f"dtype must be one of float32/float16/bfloat16, got {self.dtype!r}"
            )


@dataclass(frozen=True)
class ClipTextConfig:
    """Configuration for the frozen CLIP ViT-B/32 text tower.

    prompts: [N] strings -> embeddings: [N, max_length, 512] + mask [N, max_length]
    """

    model_dir: Path
    max_length: int = 77
    device: str = "cuda"
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {self.max_length}")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError(
                f"dtype must be one of float32/float16/bfloat16, got {self.dtype!r}"
            )


def load_data_config(path: Path) -> DataConfig:
    """Parse the data YAML into dataclasses; reject missing sections early."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a mapping")

    dataset_raw = raw.get("dataset")
    preprocess_raw = raw.get("preprocess")
    if not isinstance(dataset_raw, dict):
        raise ValueError(f"{path}: missing 'dataset' section")
    if not isinstance(preprocess_raw, dict):
        raise ValueError(f"{path}: missing 'preprocess' section")

    dataset = DatasetConfig(
        repo_id=_require_str(dataset_raw, "repo_id", path),
        raw_dir=Path(_require_str(dataset_raw, "raw_dir", path)),
        allow_patterns=tuple(
            dataset_raw.get("allow_patterns", ("data/*.parquet",))
        ),
    )
    preprocess = PreprocessConfig(
        output_dir=Path(_require_str(preprocess_raw, "output_dir", path)),
        target_fps=float(preprocess_raw.get("target_fps", 10.0)),
        num_frames=int(preprocess_raw.get("num_frames", 50)),
        frame_width=int(preprocess_raw.get("frame_width", 160)),
        frame_height=int(preprocess_raw.get("frame_height", 120)),
        prefer_min_duration_s=float(
            preprocess_raw.get("prefer_min_duration_s", 5.0)
        ),
        seed=int(preprocess_raw.get("seed", 0)),
        batch_size=int(preprocess_raw.get("batch_size", 64)),
        preview_clips=int(preprocess_raw.get("preview_clips", 8)),
        save_clip_files=bool(preprocess_raw.get("save_clip_files", True)),
    )
    return DataConfig(dataset=dataset, preprocess=preprocess)


def _require_str(section: dict[str, Any], key: str, path: Path) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: '{key}' must be a non-empty string")
    return value


@dataclass(frozen=True)
class LatentCacheConfig:
    """Offline latent + text cache configuration.

    video uint8 [N, 50, 120, 160, 3] -> latents fp16 [N, 16, 13, 15, 20]
    prompts [P] str -> text_embeds fp16 [P+1, 77, 512] + mask uint8 [P+1, 77]
    """

    source_dir: Path
    output_dir: Path
    vae: WanVaeConfig
    text: ClipTextConfig
    splits: tuple[str, ...] = ("train", "test")
    encode_frames: int = 49
    batch_size: int = 8
    save_dtype: str = "float16"

    def __post_init__(self) -> None:
        if self.encode_frames < 1 or self.encode_frames % 4 != 1:
            raise ValueError(
                f"encode_frames must satisfy T % 4 == 1, got {self.encode_frames}"
            )
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.save_dtype not in ("float16", "float32"):
            raise ValueError(
                f"save_dtype must be float16 or float32, got {self.save_dtype!r}"
            )
        if not self.splits:
            raise ValueError("splits must not be empty")


def load_wan_vae_config(path: Path) -> WanVaeConfig:
    """Parse the Wan2.1 VAE YAML into a dataclass; reject bad fields early."""
    return _parse_wan_vae(_load_mapping(path), path)


def load_clip_text_config(path: Path) -> ClipTextConfig:
    """Parse the CLIP text YAML into a dataclass; reject bad fields early."""
    return _parse_clip_text(_load_mapping(path), path)


def load_latent_cache_config(path: Path) -> LatentCacheConfig:
    """Parse the latent cache YAML with nested vae/text sections."""
    raw = _load_mapping(path)
    vae_raw, text_raw = raw.get("vae"), raw.get("text")
    if not isinstance(vae_raw, dict):
        raise ValueError(f"{path}: missing 'vae' section")
    if not isinstance(text_raw, dict):
        raise ValueError(f"{path}: missing 'text' section")
    splits_raw = raw.get("splits", ["train", "test"])
    if not isinstance(splits_raw, list) or not splits_raw:
        raise ValueError(f"{path}: 'splits' must be a non-empty list")
    return LatentCacheConfig(
        source_dir=Path(_require_str(raw, "source_dir", path)),
        output_dir=Path(_require_str(raw, "output_dir", path)),
        vae=_parse_wan_vae(vae_raw, path),
        text=_parse_clip_text(text_raw, path),
        splits=tuple(str(split) for split in splits_raw),
        encode_frames=int(raw.get("encode_frames", 49)),
        batch_size=int(raw.get("batch_size", 8)),
        save_dtype=str(raw.get("save_dtype", "float16")),
    )


def _load_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    return raw


def _parse_wan_vae(raw: dict[str, Any], path: Path) -> WanVaeConfig:
    z_dim_raw = raw.get("z_dim", 16)
    if not isinstance(z_dim_raw, int) or z_dim_raw <= 0:
        raise ValueError(f"{path}: 'z_dim' must be a positive int")
    dtype_raw = raw.get("dtype", "bfloat16")
    if dtype_raw not in ("float32", "float16", "bfloat16"):
        raise ValueError(
            f"{path}: 'dtype' must be one of float32/float16/bfloat16, "
            f"got {dtype_raw!r}"
        )
    device_raw = raw.get("device", "cuda")
    if not isinstance(device_raw, str) or not device_raw:
        raise ValueError(f"{path}: 'device' must be a non-empty string")
    return WanVaeConfig(
        vae_checkpoint=Path(_require_str(raw, "vae_checkpoint", path)),
        vae_module_path=Path(_require_str(raw, "vae_module_path", path)),
        z_dim=z_dim_raw,
        device=device_raw,
        dtype=dtype_raw,
    )


def _parse_clip_text(raw: dict[str, Any], path: Path) -> ClipTextConfig:
    max_length = raw.get("max_length", 77)
    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"{path}: 'max_length' must be a positive int")
    dtype = raw.get("dtype", "bfloat16")
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError(
            f"{path}: 'dtype' must be one of float32/float16/bfloat16, got {dtype!r}"
        )
    device = raw.get("device", "cuda")
    if not isinstance(device, str) or not device:
        raise ValueError(f"{path}: 'device' must be a non-empty string")
    return ClipTextConfig(
        model_dir=Path(_require_str(raw, "model_dir", path)),
        max_length=max_length,
        device=device,
        dtype=dtype,
    )
