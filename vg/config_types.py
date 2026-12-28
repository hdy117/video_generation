"""运行时配置 dataclass 定义。

JSON 配置先经 proto（``vg_config.proto``）校验，再转换为这里的 frozen dataclass。
所有 dataclass 不可变，可安全在组件之间传递。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# 支持的精度名称（与 proto 中的 DType 枚举名一致）
_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")


@dataclass(frozen=True)
class DatasetConfig:
    """数据集下载配置。

    raw_dir: 本地存放 parquet shard 的根目录。
    allow_patterns: 传给 ModelScope 的文件匹配模式。
    """

    repo_id: str
    raw_dir: Path
    allow_patterns: tuple[str, ...] = ("data/*.parquet",)


@dataclass(frozen=True)
class PreprocessConfig:
    """视频预处理配置（解码 → 10 Hz 采样 → resize → 固定帧数窗口）。

    output_dir: 预处理产物目录。
    num_frames / frame_width / frame_height: 目标规格（50 帧 / 160×120）。
    prefer_min_duration_s: 只保留时长 >= 该值的 clip；更短的直接丢弃。
    """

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
    """数据阶段总配置：dataset + preprocess 两段。"""

    dataset: DatasetConfig
    preprocess: PreprocessConfig = field(
        default_factory=lambda: PreprocessConfig(Path("data/processed"))
    )


@dataclass(frozen=True)
class WanVaeConfig:
    """frozen Wan2.1 VAE adapter 的配置。

    video: [B, 3, T, H, W] -> latent: [B, 16, (T-1)//4+1, H/8, W/8]
    T 必须满足 T % 4 == 1，H、W 必须被 8 整除。
    """

    vae_checkpoint: Path
    vae_module_path: Path
    z_dim: int = 16
    device: str = "cuda"
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        # 校验 latent 通道数是正整数
        if self.z_dim <= 0:
            raise ValueError(f"z_dim must be positive, got {self.z_dim}")
        # 校验精度名称合法
        if self.dtype not in _DTYPES:
            raise ValueError(
                f"dtype must be one of float32/float16/bfloat16, got {self.dtype!r}"
            )


@dataclass(frozen=True)
class ClipTextConfig:
    """frozen CLIP ViT-B/32 文本塔的配置。

    prompts: [N] strings -> embeddings: [N, max_length, 512] + mask [N, max_length]
    """

    model_dir: Path
    max_length: int = 77
    device: str = "cuda"
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        # 最大 token 长度必须为正
        if self.max_length <= 0:
            raise ValueError(f"max_length must be positive, got {self.max_length}")
        # 校验精度名称合法
        if self.dtype not in _DTYPES:
            raise ValueError(
                f"dtype must be one of float32/float16/bfloat16, got {self.dtype!r}"
            )


@dataclass(frozen=True)
class LatentCacheConfig:
    """离线 latent + text cache 的配置。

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
        # Wan VAE 要求时间维 T = 4k + 1
        if self.encode_frames < 1 or self.encode_frames % 4 != 1:
            raise ValueError(
                f"encode_frames must satisfy T % 4 == 1, got {self.encode_frames}"
            )
        # batch size 必须为正
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        # 缓存只支持 fp16 / fp32
        if self.save_dtype not in ("float16", "float32"):
            raise ValueError(
                f"save_dtype must be float16 or float32, got {self.save_dtype!r}"
            )
        # 至少要有一个 split
        if not self.splits:
            raise ValueError("splits must not be empty")


@dataclass(frozen=True)
class ModelConfig:
    """DiT 模型配置。

    latent: [B, in_channels, latent_frames, latent_height, latent_width]
        -> patchify -> tokens [B, N, dim]
    对 Wan-VAE latent [B, 16, 13, 15, 20] 做 1×2×2 patch、H pad 15→16，
    token 数为 13 × 8 × 10 = 1,040，patch 维度 16×2×2 = 64。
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
    n_kv_head: int | None = None
    grad_checkpoint: bool = False
    t_total: int = 25

    def __post_init__(self) -> None:
        # 所有尺寸/数量字段必须为正整数
        for name in (
            "in_channels", "patch_size_t", "patch_size_h", "patch_size_w",
            "dim", "num_layers", "num_heads", "latent_frames",
            "latent_height", "latent_width", "text_dim", "text_max_length",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        # attention head 数必须整除隐藏维度
        if self.dim % self.num_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})"
            )
        # 可选 GQA/MQA：n_kv_head 必须是正数且整除 num_heads
        if self.n_kv_head is not None:
            if self.n_kv_head <= 0:
                raise ValueError("n_kv_head must be positive")
            if self.num_heads % self.n_kv_head != 0:
                raise ValueError(
                    f"num_heads ({self.num_heads}) must be divisible by "
                    f"n_kv_head ({self.n_kv_head})"
                )
        # 时间步离散 embedding 桶数 T_total 必须是正整数
        if self.t_total <= 0:
            raise ValueError(f"t_total must be positive, got {self.t_total}")
        # 不允许 pad 时，latent 各维必须能被对应 patch 整除
        if not self.pad_to_patch_multiple:
            checks: tuple[tuple[int, int, str], ...] = (
                (self.latent_frames, self.patch_size_t, "latent_frames"),
                (self.latent_height, self.patch_size_h, "latent_height"),
                (self.latent_width, self.patch_size_w, "latent_width"),
            )
            for dim, patch, name in checks:
                if dim % patch != 0:
                    raise ValueError(f"{name} must be divisible by patch size")


@dataclass(frozen=True)
class TrainingConfig:
    """DiT flow-matching 训练配置。"""

    run_name: str = "dit_flow"
    output_dir: Path = Path("outputs/dit_flow")
    data_dir: Path = Path("data/latents/ucf101_51va")
    model_config: Path = Path("configs/model_dit.json")
    seed: int = 0
    batch_size: int = 16
    steps: int = 60000
    learning_rate: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    lr_schedule: str = "cosine"
    eta_min: float = 0.0
    grad_clip: float = 1.0
    precision: str = "bf16"
    ema_decay: float = 0.9999
    checkpoint_every: int = 5000
    sample_every: int = 5000
    eval_every: int = 0
    test_loss_every: int = 0
    test_loss_samples: int = 0
    prompt_dropout: float = 0.1
    device: str = "cuda"
    resume_from: Path | None = None

    def __post_init__(self) -> None:
        # 实验名不能为空
        if not self.run_name:
            raise ValueError("run_name must be non-empty")
        # 步数/批大小/学习率必须为正
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        # prompt dropout 是概率，必须在 [0, 1]
        if not (0.0 <= self.prompt_dropout <= 1.0):
            raise ValueError("prompt_dropout must be in [0, 1]")
        # 精度只接受 bf16/fp16/fp32
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(
                f"precision must be bf16/fp16/fp32, got {self.precision!r}"
            )
        # 学习率调度只接受 cosine/constant
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"lr_schedule must be cosine/constant, got {self.lr_schedule!r}"
            )
        # cosine 终值 eta_min 必须在 [0, learning_rate]
        if not (0.0 <= self.eta_min <= self.learning_rate):
            raise ValueError(
                f"eta_min must be in [0, learning_rate={self.learning_rate}], "
                f"got {self.eta_min}"
            )
        # eval_every 为负数非法（0 表示关闭周期评估）
        if self.eval_every < 0:
            raise ValueError(f"eval_every must be >= 0, got {self.eval_every}")
        # 轻量 test loss 配置：间隔/采样条数不能为负（0 = 关闭 / 全量）
        if self.test_loss_every < 0:
            raise ValueError(
                f"test_loss_every must be >= 0, got {self.test_loss_every}"
            )
        if self.test_loss_samples < 0:
            raise ValueError(
                f"test_loss_samples must be >= 0, got {self.test_loss_samples}"
            )
