"""Build concrete components from typed configuration."""

from __future__ import annotations

from videogen.config import (
    ClipTextConfig,
    DataConfig,
    DatasetConfig,
    LatentCacheConfig,
    WanVaeConfig,
)
from videogen.data.captions import CaptionBank
from videogen.data.download import DatasetDownloader
from videogen.data.exporter import ClipFileExporter
from videogen.data.frame_sampling import TemporalSampler
from videogen.data.frame_transform import FrameResizer
from videogen.data.latent_cache import LatentCachePipeline
from videogen.data.pipeline import PreprocessPipeline
from videogen.data.preprocess import ClipPreprocessor
from videogen.data.report import MetaWriter
from videogen.data.scanner import DatasetScanner
from videogen.data.selection import DurationSelector
from videogen.models.clip_text_encoder import ClipTextEncoder
from videogen.models.wan_vae import (
    WanVaeAdapter,
    load_wan_vae_module,
    resolve_dtype,
)
from videogen.utils.preview import DataPreviewWriter
from videogen.utils.video_io import AvVideoReader


def build_downloader(config: DatasetConfig) -> DatasetDownloader:
    """Construct a ModelScope dataset downloader."""
    return DatasetDownloader(
        repo_id=config.repo_id,
        local_dir=config.raw_dir,
        allow_patterns=config.allow_patterns,
    )


def build_wan_vae(config: WanVaeConfig) -> WanVaeAdapter:
    """Construct the frozen Wan2.1 VAE adapter from Wan's own checkpoint."""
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
    """Construct the frozen CLIP text tower from its config."""
    return ClipTextEncoder(
        config.model_dir,
        device=config.device,
        dtype=resolve_dtype(config.dtype),
        max_length=config.max_length,
    )


def build_latent_cache_pipeline(
    config: LatentCacheConfig,
) -> LatentCachePipeline:
    """Wire the offline latent + text cache pipeline from its config."""
    return LatentCachePipeline(
        config=config,
        vae=build_wan_vae(config.vae),
        text_encoder=build_clip_text_encoder(config.text),
    )


def build_clip_exporter(config: DataConfig) -> ClipFileExporter:
    """Construct the per-clip .npy + .mp4 + .txt exporter."""
    return ClipFileExporter(
        target_fps=config.preprocess.target_fps,
        caption_bank=CaptionBank(),
    )


def build_data_preprocessor(config: DataConfig) -> PreprocessPipeline:
    """Wire the preprocessing pipeline from the JSON-backed config."""
    preprocess = config.preprocess
    captions = CaptionBank()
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
