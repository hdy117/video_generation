#!/usr/bin/env python
"""把预处理后的视频 clip 与文本 prompt 编码成离线 latent/text cache。"""

from __future__ import annotations

import argparse
from pathlib import Path

from vg.config import load_latent_cache_config
from vg.factory import build_latent_cache_pipeline

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/latent_cache.json")


def parse_args() -> argparse.Namespace:
    """解析命令行参数（仅 --config）。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """运行缓存流水线并打印结果摘要。"""
    args: argparse.Namespace = parse_args()
    config = load_latent_cache_config(args.config)
    report = build_latent_cache_pipeline(config).run()

    print(f"cache written to {report.output_dir}")
    for split, count in report.split_counts.items():
        print(f"  {split:5s}: {count} latents, shape per clip {report.latent_shape}")
    print(f"  text prompts: {report.text_rows} rows (last row = empty CFG prompt)")


if __name__ == "__main__":
    main()
