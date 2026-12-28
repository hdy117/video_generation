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
from vg.training.evaluator import TestLossTracker, TrainingEvaluator
from vg.utils.checkpoint import TorchCheckpointStore
from vg.utils.dtypes import resolve_autocast_dtype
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
    """按 ModelConfig 构造 DiTCustom（2 分支 SDPA + 共享 FFN + 3D RoPE）。

    几何参数（in_channels / patch_size / latent_shape）来自 ModelConfig：
    默认 patch 1×2×2（token 网格 13×8×10=1040）；patch 1×1×1 时不下采样
    （网格 13×15×20=3900，patch_dim 16）。
    """
    if not float(config.mlp_ratio).is_integer():
        raise ValueError(
            f"DiTCustom requires integer mlp_ratio (ffn_factor), got {config.mlp_ratio}"
        )
    return DiTCustom(
        d_model=config.dim,
        n_head=config.num_heads,
        n_kv_head=config.n_kv_head,
        n_layer=config.num_layers,
        drop_out=config.dropout,
        ffn_factor=int(config.mlp_ratio),
        grad_checkpoint=config.grad_checkpoint,
        T_total=config.t_total,
        in_channels=config.in_channels,
        patch_size=(config.patch_size_t, config.patch_size_h, config.patch_size_w),
        latent_shape=(
            config.latent_frames,
            config.latent_height,
            config.latent_width,
        ),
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
    """LR 调度：linear warmup（warmup_steps）后按 cosine（衰减到 eta_min）/ constant。"""
    warmup: int = max(1, int(config.warmup_steps))
    total: int = max(1, int(config.steps))
    base_lr: float = float(config.learning_rate)
    # cosine 终值占比：progress=1 时 lr_lambda = eta_min / learning_rate
    min_ratio: float = float(config.eta_min) / base_lr if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        # step 从 0 开始（PyTorch LambdaLR 在第一次 optimizer.step 后调用）
        if step < warmup:
            return float(step + 1) / float(warmup)
        if config.lr_schedule == "constant":
            return 1.0
        progress: float = float(step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine: float = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_latent_dataset(
    data_dir: Path,
    split: str = "train",
    *,
    prompt_dropout: float = 0.0,
    seed: int = 0,
    max_items: int | None = None,
    indices: Sequence[int] | None = None,
    labels: Sequence[int] | None = None,
) -> LatentDataset:
    """构造只读 latent/text cache 的数据集。"""
    return LatentDataset(
        data_dir=data_dir,
        split=split,
        prompt_dropout=prompt_dropout,
        seed=seed,
        max_items=max_items,
        indices=indices,
        labels=labels,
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
    eval_class_indices: Sequence[int] | None = None,
    clip_model_dir: Path = Path("ckpt/clip-vit-base-patch32"),
    eval_loss_batch_size: int = 8,
) -> DiTTrainer:
    """按训练配置装配 DiTTrainer（model / optimizer / scheduler / EMA / flow / logger / checkpoint）。

    arch: 'dit'（默认）或 'dit_custom'。

    - config.sample_every > 0 且提供 wan_vae_config：注入 PeriodicSampler（旧采样回调）
    - config.eval_every > 0 且提供 wan_vae_config：注入 TrainingEvaluator
      （全类 1 视频/类 + test flow loss + CLIPScore，写 output_dir/evals/step_*/）
    - config.test_loss_every > 0：注入轻量 TestLossTracker（只算 test flow loss，
      写 TensorBoard `test/loss` 与 output_dir/test_loss_history.json）
    """
    model: nn.Module = build_model(model_config, arch).to(device)
    optimizer = build_dit_optimizer(model, config)
    scheduler = build_dit_scheduler(optimizer, config)
    ema: EMA = EMA(model, decay=config.ema_decay)
    flow: RectifiedFlow = build_flow()
    output_dir: Path = Path(config.output_dir)
    # CSV + TensorBoard 双写（TensorBoard 曲线：output_dir/tensorboard）
    tb_logger: TensorBoardMetricsLogger = TensorBoardMetricsLogger(
        output_dir / "tensorboard"
    )
    metrics_logger: CompositeMetricsLogger = CompositeMetricsLogger(
        [
            CsvMetricsLogger(output_dir / "metrics.csv"),
            tb_logger,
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
    # eval / 轻量 test loss 共用同一份 test split 数据集；
    # 只取训练用到的类别（与训练集类别一致），不再每次全量 51 类
    eval_classes: tuple[int, ...] = (
        tuple(int(index) for index in eval_class_indices)
        if eval_class_indices is not None
        else dataset.class_indices
    )
    test_dataset: LatentDataset | None = None
    if config.eval_every > 0 or config.test_loss_every > 0:
        test_dataset = build_latent_dataset(
            config.data_dir,
            split="test",
            prompt_dropout=0.0,
            seed=config.seed,
            labels=eval_classes,
        )
    on_eval: TrainingEvaluator | None = None
    if config.eval_every > 0:
        if wan_vae_config is None:
            raise ValueError(
                "eval_every > 0 requires wan_vae_config (for video decoding)"
            )
        if test_dataset is None:
            raise ValueError("test_dataset is required when eval_every > 0")
        vae_config: WanVaeConfig = wan_vae_config
        eval_autocast: torch.dtype | None = (
            resolve_autocast_dtype(config.precision)
            if device.type == "cuda"
            else None
        )
        on_eval = TrainingEvaluator(
            model=model,
            flow=flow,
            sampler=build_euler_sampler(
                num_steps=sample_steps, guidance_scale=guidance_scale
            ),
            test_dataset=test_dataset,
            output_dir=output_dir / "evals",
            vae_factory=lambda: build_wan_vae(vae_config),
            clip_factory=lambda: build_clip_image_encoder(
                clip_model_dir, device=str(device), dtype=torch.bfloat16
            ),
            class_indices=eval_classes,
            seed=config.seed,
            loss_batch_size=eval_loss_batch_size,
            device=device,
            tb_logger=tb_logger,
            autocast_dtype=eval_autocast,
        )
    on_test_loss: TestLossTracker | None = None
    if config.test_loss_every > 0:
        if test_dataset is None:
            raise ValueError(
                "test_dataset is required when test_loss_every > 0"
            )
        # 规范：固定取与 batch_size 等大的 test 子集（显式 >0 可覆盖）
        test_loss_num_samples: int = (
            config.test_loss_samples
            if config.test_loss_samples > 0
            else config.batch_size
        )
        test_loss_autocast: torch.dtype | None = None
        if device.type == "cuda" and config.precision != "fp32":
            test_loss_autocast = (
                torch.bfloat16
                if config.precision == "bf16"
                else torch.float16
            )
        on_test_loss = TestLossTracker(
            model=model,
            flow=flow,
            test_dataset=test_dataset,
            output_dir=output_dir,
            seed=config.seed,
            num_samples=test_loss_num_samples,
            device=device,
            tb_logger=tb_logger,
            autocast_dtype=test_loss_autocast,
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
        on_eval=on_eval,
        on_test_loss=on_test_loss,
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
