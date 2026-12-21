#!/usr/bin/env python
"""把 UCF101-51VA 预处理成 160x120 / 10 Hz / 50 帧的 .npy 数组。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vg.config import load_data_config
from vg.factory import build_data_preprocessor

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    """解析命令行参数（仅 --config）。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """运行两遍预处理并打印每个 split 的统计。"""
    args: argparse.Namespace = parse_args()
    config = load_data_config(args.config)

    report = build_data_preprocessor(config).run()

    print(f"preprocessed data written to {report.output_dir}")
    for split, stats in report.splits.items():
        print(
            f"  {split:5s}: scanned={stats.num_scanned} "
            f"selected={stats.num_selected} written={stats.num_written} "
            f"too_short={stats.num_too_short} "
            f"skipped_short={stats.num_skipped_short} "
            f"failures={stats.num_decode_failures}"
        )
    for split in report.splits:
        array = np.load(report.output_dir / f"{split}.npy", mmap_mode="r")
        labels = np.load(report.output_dir / f"{split}_labels.npy")
        print(
            f"  {split} array: shape={array.shape} dtype={array.dtype} "
            f"labels={labels.shape}"
        )
        if split in report.clip_files:
            print(
                f"  {split} clip files: {report.clip_files[split]} "
                f".npy + .mp4 pairs under {report.output_dir / 'clips' / split}"
            )
    print(f"  classes: {len(report.class_names)}")


if __name__ == "__main__":
    main()
