"""根据类型化配置（dataclass）构造具体组件（统一入口）。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn

from vg.config import (
    ClipTextConfig,
    DataConfig,
    DatasetConfig,
    LatentCacheConfig,
    ModelConfig,
    TrainingConfig,
    WanVaeConfig,
)
from vg.data.captions import CaptionBank
from vg.data.download import DatasetDownloader
from vg.data.exporter import ClipFileExporter
from vg.data.frame_sampling import TemporalSampler
from vg.data.frame_transform import FrameResizer
from vg.data.latent_cache import LatentCachePipeline
from vg.data.pipeline import PreprocessPipeline
from vg.data.preprocess import ClipPreprocessor
from vg.data.report import MetaWriter
from vg.data.scanner import DatasetScanner
from vg.data.selection import DurationSelector
from vg.data.dataset import LatentDataset
from vg.models.clip_image_encoder import ClipImageEncoder
from vg.models.clip_text_encoder import ClipTextEncoder
from vg.models.dit import DiT
from vg.models.dit_custom import DiTCustom
from vg.models.flow import RectifiedFlow
from vg.models.wan_vae import (
    WanVaeAdapter,
    load_wan_vae_module,
    resolve_dtype,
)
from vg.sampling.euler import EulerSampler
from vg.sampling.periodic import PeriodicSampler
from vg.training.dit_trainer import DiTTrainer
from vg.training.ema import EMA
from vg.utils.checkpoint import TorchCheckpointStore
from vg.utils.metrics import (
    CompositeMetricsLogger,
    CsvMetricsLogger,
    TensorBoardMetricsLogger,
)
from vg.utils.preview import DataPreviewWriter
from vg.utils.video_io import AvVideoReader


def build_downloader(config: DatasetConfig) -> DatasetDownloader:
    """构造 ModelScope 数据集下载器。"""
    return DatasetDownloader(
        repo_id=config.repo_id,
        local_dir=config.raw_dir,
        allow_patterns=config.allow_patterns,
    )


def build_wan_vae(config: WanVaeConfig) -> WanVaeAdapter:
    """从 Wan 官方权重构造 frozen Wan2.1 VAE adapter。

    步骤：按路径加载 wan/modules/vae.py（不改源码）→ 实例化官方 WanVAE 包装类
    → 把内部 model 与 mean/std scale 交给 WanVaeAdapter。
    """
    module = load_wan_vae_module(config.vae_module_path)
    dtype = resolve_dtype(config.dtype)
    wrapper = module.WanVAE(
        z_dim=config.z_dim,
        vae_pth=str(config.vae_checkpoint),
        dtype=dtype,
        device=config.device,
    )
    return WanVaeAdapter(
        wrapper.model,
        wrapper.scale,
        device=config.device,
        dtype=dtype,
        z_dim=config.z_dim,
    )


def build_clip_text_encoder(config: ClipTextConfig) -> ClipTextEncoder:
    """构造 frozen CLIP 文本编码器。"""
    return ClipTextEncoder(
        config.model_dir,
        device=config.device,
        dtype=resolve_dtype(config.dtype),
        max_length=config.max_length,
    )


def build_latent_cache_pipeline(
    config: LatentCacheConfig,
) -> LatentCachePipeline:
    """装配离线 latent + text cache 流水线。"""
    return LatentCachePipeline(
        config=config,
        vae=build_wan_vae(config.vae),
        text_encoder=build_clip_text_encoder(config.text),
    )


def build_clip_exporter(config: DataConfig) -> ClipFileExporter:
    """构造逐 clip 的 .npy + .mp4 + .txt 导出器。"""
    return ClipFileExporter(
        target_fps=config.preprocess.target_fps,
        caption_bank=CaptionBank(),
    )


def build_data_preprocessor(config: DataConfig) -> PreprocessPipeline:
    """根据 JSON 配置装配两遍扫描的预处理流水线。"""
    preprocess = config.preprocess
    captions = CaptionBank()
    # 单条 clip 构造器：时间采样 + resize
    builder = ClipPreprocessor(
        sampler=TemporalSampler(
            num_frames=preprocess.num_frames,
            target_fps=preprocess.target_fps,
        ),
        resizer=FrameResizer(
            width=preprocess.frame_width,
            height=preprocess.frame_height,
        ),
    )
    # 时长过滤：只保留 >= prefer_min_duration_s 的 clip
    selector = DurationSelector(
        min_duration_s=preprocess.prefer_min_duration_s,
    )
    return PreprocessPipeline(
        config=config,
        scanner=DatasetScanner(
            AvVideoReader(), batch_size=preprocess.batch_size
        ),
        builder=builder,
        selector=selector,
        captions=captions,
        previews=DataPreviewWriter(),
        meta_writer=MetaWriter(config),
        exporter=ClipFileExporter(
            target_fps=preprocess.target_fps,
            caption_bank=captions,
        ),
    )


def build_dit(config: ModelConfig) -> DiT:
    """按 ModelConfig 构造 DiT（patchify + adaLN-Zero blocks + unpatchify）。"""
    return DiT(config)


def build_dit_custom(config: ModelConfig) -> DiTCustom:
    """按 ModelConfig 构造 DiTCustom（3 分支 SDPA + 共享 FFN + 3D RoPE）。

    DiTCustom 的 patch 几何固定为 Wan2.1 latent 的 16×13×15×20 / patch 1×2×2，
    配置里其它几何参数直接报错，避免静默训练错形状。
    """
    if not float(config.mlp_ratio).is_integer():
        raise ValueError(
            f"DiTCustom requires integer mlp_ratio (ffn_factor), got {config.mlp_ratio}"
        )
    geometry: tuple[tuple[object, object, str], ...] = (
        (config.in_channels, 16, "in_channels"),
        (config.latent_frames, 13, "latent_frames"),
        (config.latent_height, 15, "latent_height"),
        (config.latent_width, 20, "latent_width"),
        (
            (config.patch_size_t, config.patch_size_h, config.patch_size_w),
            (1, 2, 2),
            "patch_size_t/h/w",
        ),
    )
    for actual, expected, name in geometry:
        if actual != expected:
            raise ValueError(
                f"DiTCustom requires {name}={expected}, got {actual}"
            )
    return DiTCustom(
        d_model=config.dim,
        n_head=config.num_heads,
        n_layer=config.num_layers,
        drop_out=config.dropout,
        ffn_factor=int(config.mlp_ratio),
    )


def build_model(config: ModelConfig, arch: str = "dit") -> nn.Module:
    """按架构名构造模型：'dit'（默认）或 'dit_custom'。"""
    if arch == "dit":
        return build_dit(config)
    if arch == "dit_custom":
        return build_dit_custom(config)
    raise ValueError(f"unknown arch '{arch}'; expected 'dit' or 'dit_custom'")


def build_flow() -> RectifiedFlow:
    """构造 rectified flow 工具（插值 / velocity target / MSE loss）。"""
    return RectifiedFlow()


def build_dit_optimizer(
    model: nn.Module, config: TrainingConfig
) -> torch.optim.AdamW:
    """AdamW 优化器（betas / weight_decay 来自训练配置）。"""
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )


def build_dit_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainingConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    """LR 调度：linear warmup（warmup_steps）后按 cosine / constant。"""
    warmup: int = max(1, int(config.warmup_steps))
    total: int = max(1, int(config.steps))

    def lr_lambda(step: int) -> float:
        # step 从 0 开始（PyTorch LambdaLR 在第一次 optimizer.step 后调用）
        if step < warmup:
            return float(step + 1) / float(warmup)
        if config.lr_schedule == "constant":
            return 1.0
        progress: float = float(step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_latent_dataset(
    data_dir: Path,
    split: str = "train",
    *,
    prompt_dropout: float = 0.0,
    seed: int = 0,
    max_items: int | None = None,
    indices: Sequence[int] | None = None,
) -> LatentDataset:
    """构造只读 latent/text cache 的数据集。"""
    return LatentDataset(
        data_dir=data_dir,
        split=split,
        prompt_dropout=prompt_dropout,
        seed=seed,
        max_items=max_items,
        indices=indices,
    )


def build_dit_trainer(
    config: TrainingConfig,
    model_config: ModelConfig,
    dataset: LatentDataset,
    device: torch.device,
    *,
    wan_vae_config: WanVaeConfig | None = None,
    sample_class_indices: Sequence[int] = (0, 6, 33, 45),
    sample_steps: int = 25,
    guidance_scale: float = 4.0,
    arch: str = "dit",
) -> DiTTrainer:
    """按训练配置装配 DiTTrainer（model / optimizer / scheduler / EMA / flow / logger / checkpoint）。

    arch: 'dit'（默认）或 'dit_custom'。

    当 config.sample_every > 0 且提供 wan_vae_config 时，注入 PeriodicSampler：
    每 sample_every 步用固定 prompt 采样并写 outputs/{run}/samples/step_*/。
    """
    model: nn.Module = build_model(model_config, arch).to(device)
    optimizer = build_dit_optimizer(model, config)
    scheduler = build_dit_scheduler(optimizer, config)
    ema: EMA = EMA(model, decay=config.ema_decay)
    flow: RectifiedFlow = build_flow()
    output_dir: Path = Path(config.output_dir)
    # CSV + TensorBoard 双写（TensorBoard 曲线：output_dir/tensorboard）
    metrics_logger: CompositeMetricsLogger = CompositeMetricsLogger(
        [
            CsvMetricsLogger(output_dir / "metrics.csv"),
            TensorBoardMetricsLogger(output_dir / "tensorboard"),
        ]
    )
    checkpoint: TorchCheckpointStore = TorchCheckpointStore(
        output_dir / "checkpoints"
    )
    on_sample: PeriodicSampler | None = None
    if config.sample_every > 0 and wan_vae_config is not None:
        on_sample = PeriodicSampler(
            model=model,
            sampler=build_euler_sampler(
                num_steps=sample_steps, guidance_scale=guidance_scale
            ),
            text_cache=dataset.text_cache,
            output_dir=output_dir / "samples",
            vae_factory=lambda: build_wan_vae(wan_vae_config),
            class_indices=sample_class_indices,
            seed=config.seed,
            device=device,
        )
    return DiTTrainer(
        config=config,
        model_config=model_config,
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        scheduler=scheduler,
        ema=ema,
        flow=flow,
        logger=metrics_logger,
        checkpoint=checkpoint,
        device=device,
        on_sample=on_sample,
    )


def build_euler_sampler(
    num_steps: int = 25, guidance_scale: float = 4.0
) -> EulerSampler:
    """构造 Euler ODE 采样器。"""
    return EulerSampler(num_steps=num_steps, guidance_scale=guidance_scale)


def build_clip_image_encoder(
    model_dir: Path, *, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
) -> ClipImageEncoder:
    """构造 frozen CLIP 图像/文本 encoder（评估 CLIPScore 用）。"""
    return ClipImageEncoder(model_dir, device=device, dtype=dtype)
