#!/usr/bin/env python
"""从 ModelScope 下载 MTEB/UCF101-51VA，并校验 shard 布局。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from vg.config import load_data_config
from vg.data.parquet_source import ParquetVideoSource, discover_split_files
from vg.factory import build_downloader

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    """解析命令行参数（仅 --config）。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """下载数据集并打印每个 split 的 shard 数与行数。"""
    args: argparse.Namespace = parse_args()
    config = load_data_config(args.config)

    path = build_downloader(config.dataset).download()
    groups: dict[str, list[Path]] = discover_split_files(Path(path))

    total: int = 0
    print(f"dataset ready at {path}")
    for split, files in groups.items():
        rows = sum(pq.ParquetFile(file).metadata.num_rows for file in files)
        total += rows
        print(f"  {split:5s}: {len(files):2d} shards, {rows} clips")
    print(f"  total: {total} clips")

    class_names = ParquetVideoSource.label_names(groups["train"][0])
    print(f"  classes: {len(class_names)}")


if __name__ == "__main__":
    main()
