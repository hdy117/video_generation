#!/usr/bin/env python
"""把预处理后的可变长度 clip 裁成固定窗口（默认 49 帧）并 VAE encode 成 latent cache。

裁剪规则：window_frames=49（Wan VAE T % 4 == 1），stride_frames=28
（相邻 crop 重叠 21 帧 = 42.9% <= 窗口一半）；每个 crop 独立 VAE encode。
文本缓存（text_embeds / text_mask / text_index）从 base cache 复制。

示例（5 类 49 帧 cache）：
    PYTHONPATH=. python scripts/cache_latent_crops.py \
        --output-dir data/latents/ucf101_51va_49f_s28_5cls --classes 0,1,2,3,4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vg.config import load_wan_vae_config
from vg.data.crop_cache import CropLatentCachePipeline
from vg.factory import build_wan_vae

DEFAULT_SOURCE_DIR: Path = Path("data/processed/ucf101_51va")
DEFAULT_BASE_CACHE_DIR: Path = Path("data/latents/ucf101_51va")
DEFAULT_OUTPUT_DIR: Path = Path("data/latents/ucf101_51va_49f_s28")
DEFAULT_VAE_CONFIG: Path = Path("configs/wan_vae.json")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--base-cache-dir", type=Path, default=DEFAULT_BASE_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--vae-config", type=Path, default=DEFAULT_VAE_CONFIG)
    parser.add_argument("--window-frames", type=int, default=49)
    parser.add_argument("--stride-frames", type=int, default=28)
    parser.add_argument("--splits", type=str, default="train,test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-dtype", type=str, default="float16")
    parser.add_argument(
        "--classes",
        type=str,
        default="",
        help="只保留这些 class index（逗号分隔）；留空表示全部 51 类",
    )
    return parser.parse_args()


def main() -> None:
    """构建 crop latent cache 并打印摘要。"""
    args = parse_args()
    vae = build_wan_vae(load_wan_vae_config(args.vae_config))
    splits: tuple[str, ...] = tuple(
        token.strip() for token in args.splits.split(",") if token.strip()
    )
    classes: list[int] | None = (
        [int(token) for token in args.classes.split(",") if token.strip()]
        if args.classes.strip()
        else None
    )
    pipeline = CropLatentCachePipeline(
        source_dir=args.source_dir,
        base_cache_dir=args.base_cache_dir,
        output_dir=args.output_dir,
        vae=vae,
        window_frames=args.window_frames,
        stride_frames=args.stride_frames,
        splits=splits,
        batch_size=args.batch_size,
        save_dtype=args.save_dtype,
        class_indices=classes,
    )
    report = pipeline.run()
    print(f"crop cache written to {report.output_dir}")
    print(
        f"  window={report.window_frames} stride={report.stride_frames} "
        f"overlap={report.overlap_frames}"
    )
    for split in splits:
        print(
            f"  {split:5s}: clips={report.split_clip_counts[split]} "
            f"crops={report.split_counts[split]} "
            f"latent_shape={report.latent_shape}"
        )


if __name__ == "__main__":
    main()
