#!/usr/bin/env python
"""可变长度预处理：把 raw clip 按 T=4k+1、37 <= T <= 121 预处理好（train / test 均可）。

- 只纳入 T=4k+1 且 T >= 37 的 clip（M 不足 37 采样点的 clip 丢弃）
- 最长 T=121 帧（latent 最长 31 帧）：可用长度 >=121 的 clip 随机取 121 帧窗口；
  37..120 的 clip 取整段最大合法 4k+1（37/41/.../117）
- 输出 {split}.npy 为 [N,121,H,W,3] padding 数组 + {split}_lengths.npy（每条实际 T）
- 默认 --split both（train + test 都重新预处理）；重新导出 clips/{split}
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vg.config import load_data_config
from vg.data.variable_train import VariableTrainPreprocessor
from vg.utils.video_io import AvVideoReader

DEFAULT_CONFIG: Path = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--split",
        type=str,
        default="both",
        choices=("train", "test", "both"),
        help="要处理的 split（默认 both）",
    )
    parser.add_argument("--no-clip-files", action="store_true")
    parser.add_argument("--max-frames", type=int, default=121)
    parser.add_argument("--min-frames", type=int, default=37)
    return parser.parse_args()


def main() -> None:
    args: argparse.Namespace = parse_args()
    config = load_data_config(args.config)
    splits = ("train", "test") if args.split == "both" else (args.split,)
    for split in splits:
        preprocessor = VariableTrainPreprocessor(
            config,
            AvVideoReader(),
            split=split,
            max_frames=args.max_frames,
            min_frames=args.min_frames,
        )
        report = preprocessor.run(export_clips=not args.no_clip_files)
        print(
            f"variable preprocess [{split}] done: written={report.num_written} "
            f"too_short={report.num_too_short} failures={len(report.failures)}"
        )
        print(f"  length histogram: {report.length_histogram}")
        print(f"  clips exported: {report.clips_exported}")


if __name__ == "__main__":
    main()
