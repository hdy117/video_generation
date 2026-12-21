"""Typed runtime configs; YAML is parsed and validated against proto schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

_DTYPES = ("float32", "float16", "bfloat16")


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
        if self.dtype not in _DTYPES:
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
        if self.dtype not in _DTYPES:
            raise ValueError(
                f"dtype must be one of float32/float16/bfloat16, got {self.dtype!r}"
            )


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


@dataclass(frozen=True)
class ModelConfig:
    """DiT model configuration.

    latent: [B, in_channels, latent_frames, latent_height, latent_width]
        -> patchify -> tokens [B, N, dim]
    """

    in_channels: int = 16
    patch_size_t: int = 1
    patch_size_h: int = 2
    patch_size_w: int = 2
    dim: int = 384
    num_layers: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    latent_frames: int = 13
    latent_height: int = 15
    latent_width: int = 20
    pad_to_patch_multiple: bool = True
    text_dim: int = 512
    text_max_length: int = 77

    def __post_init__(self) -> None:
        for name in (
            "in_channels", "patch_size_t", "patch_size_h", "patch_size_w",
            "dim", "num_layers", "num_heads", "latent_frames",
            "latent_height", "latent_width", "text_dim", "text_max_length",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.dim % self.num_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if not self.pad_to_patch_multiple:
            for dim, patch, name in (
                (self.latent_frames, self.patch_size_t, "latent_frames"),
                (self.latent_height, self.patch_size_h, "latent_height"),
                (self.latent_width, self.patch_size_w, "latent_width"),
            ):
                if dim % patch != 0:
                    raise ValueError(f"{name} must be divisible by patch size")


@dataclass(frozen=True)
class TrainingConfig:
    """DiT flow-matching training configuration."""

    run_name: str = "dit_flow"
    output_dir: Path = Path("outputs/dit_flow")
    data_dir: Path = Path("data/latents/ucf101_51va")
    model_config: Path = Path("configs/model_dit.yaml")
    seed: int = 0
    batch_size: int = 16
    steps: int = 60000
    learning_rate: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    lr_schedule: str = "cosine"
    grad_clip: float = 1.0
    precision: str = "bf16"
    ema_decay: float = 0.9999
    checkpoint_every: int = 5000
    sample_every: int = 5000
    prompt_dropout: float = 0.1
    device: str = "cuda"
    resume_from: Path | None = None

    def __post_init__(self) -> None:
        if not self.run_name:
            raise ValueError("run_name must be non-empty")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not (0.0 <= self.prompt_dropout <= 1.0):
            raise ValueError("prompt_dropout must be in [0, 1]")
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(
                f"precision must be bf16/fp16/fp32, got {self.precision!r}"
            )
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"lr_schedule must be cosine/constant, got {self.lr_schedule!r}"
            )
