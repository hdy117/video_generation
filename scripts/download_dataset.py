#!/usr/bin/env python
"""Download MTEB/UCF101-51VA from ModelScope and verify the shard layout."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from videogen.config import load_data_config
from videogen.data.parquet_source import ParquetVideoSource, discover_split_files
from videogen.factory import build_downloader

DEFAULT_CONFIG = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_data_config(args.config)

    path = build_downloader(config.dataset).download()
    groups = discover_split_files(Path(path))

    total = 0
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
