#!/usr/bin/env python
"""从已预处理的数组重新导出逐 clip 的 .npy + .mp4 + .txt。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vg.config import load_data_config
from vg.factory import build_clip_exporter

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    """解析命令行参数（仅 --config）。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    """导出 clips/{split}/ 并更新 meta.json 的 clip_files 字段。"""
    args: argparse.Namespace = parse_args()
    config = load_data_config(args.config)
    output_dir: Path = config.preprocess.output_dir
    meta_path: Path = output_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found; run scripts/preprocess.py first")

    meta: dict = json.loads(meta_path.read_text())
    class_names: list[str] = meta["class_names"]
    exporter = build_clip_exporter(config)
    counts: dict[str, int] = {}
    for split in ("train", "test"):
        if not (output_dir / f"{split}.npy").exists():
            continue
        counts[split] = exporter.export_split(
            split=split,
            array_path=output_dir / f"{split}.npy",
            labels_path=output_dir / f"{split}_labels.npy",
            ids_path=output_dir / f"{split}_ids.json",
            class_names=class_names,
            clips_root=output_dir / "clips",
        )
        print(f"{split}: wrote {counts[split]} .npy + .mp4 pairs")

    meta["clip_files"] = {"root": "clips", "counts": counts}
    meta.setdefault("preprocess", {})["save_clip_files"] = True
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"clip files under {output_dir / 'clips'}")


if __name__ == "__main__":
    main()
