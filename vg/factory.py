"""根据类型化配置（dataclass）构造具体组件（统一入口）。"""

from __future__ import annotations

from vg.config import (
    ClipTextConfig,
    DataConfig,
    DatasetConfig,
    LatentCacheConfig,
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
from vg.models.clip_text_encoder import ClipTextEncoder
from vg.models.wan_vae import (
    WanVaeAdapter,
    load_wan_vae_module,
    resolve_dtype,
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
