#!/usr/bin/env python
"""VAE encode→decode 重建对比 demo：并排视频、帧网格、PSNR/SSIM 报告。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vg.config import load_latent_cache_config
from vg.data.captions import CLASS_NAMES
from vg.factory import build_wan_vae
from vg.training.vae_recon import (
    VaeReconRunner,
    select_demo_indices,
    select_stats_indices,
)
from vg.utils.seed import seed_everything

DEFAULT_CONFIG: Path = Path("configs/latent_cache.json")
DEFAULT_OUTPUT_DIR: Path = Path("outputs/vae_recon_demo")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--split", type=str, default="test", choices=("train", "test")
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="0,1,2,3,4",
        help="生成对比视频/网格的 class index 列表（逗号分隔）",
    )
    parser.add_argument(
        "--stats-per-class",
        type=int,
        default=2,
        help="每类抽多少条 clip 统计 PSNR/SSIM（0 表示跳过统计）",
    )
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="只算指标，不写 MP4/PNG",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """跑 encode→decode demo 并写 report.json。"""
    args = parse_args()
    seed_everything(args.seed)
    config = load_latent_cache_config(args.config)
    source_dir: Path = config.source_dir
    split: str = args.split
    frames_array = np.load(source_dir / f"{split}.npy", mmap_mode="r")
    lengths = np.load(source_dir / f"{split}_lengths.npy")
    labels = np.load(source_dir / f"{split}_labels.npy")
    classes: list[int] = [
        int(token) for token in args.classes.split(",") if token.strip()
    ]

    # 可选：同目录 latent cache（fp16 存储）用于验证缓存解码与现场编码解码一致
    cached_latents = None
    latents_path: Path = config.output_dir / f"latents_{split}.npy"
    lengths_path: Path = config.output_dir / f"latent_lengths_{split}.npy"
    if latents_path.is_file() and lengths_path.is_file():
        candidate = np.load(latents_path, mmap_mode="r")
        candidate_lengths = np.load(lengths_path)
        expected_lengths = (lengths - 1) // 4 + 1
        if candidate.shape[0] == len(lengths) and np.array_equal(
            candidate_lengths, expected_lengths
        ):
            cached_latents = candidate

    vae = build_wan_vae(config.vae)
    runner = VaeReconRunner(
        vae,
        class_names=CLASS_NAMES,
        output_dir=args.output_dir,
        fps=10.0,
    )

    demo_indices: list[int] = select_demo_indices(labels, lengths, classes)
    samples = runner.run_demo(
        frames_array,
        lengths,
        labels,
        demo_indices,
        cached_latents=cached_latents,
        write_videos=not args.no_videos,
    )
    stats_indices: list[int] = select_stats_indices(labels, args.stats_per_class)
    stats = runner.run_stats(frames_array, lengths, stats_indices)

    demo_psnr_mean: float | None = (
        float(np.mean([s.psnr for s in samples])) if samples else None
    )
    demo_ssim_mean: float | None = (
        float(np.mean([s.ssim for s in samples])) if samples else None
    )
    report: dict[str, object] = {
        "split": split,
        "config": str(args.config),
        "vae": {
            "checkpoint": str(config.vae.vae_checkpoint),
            "module": str(config.vae.vae_module_path),
            "dtype": config.vae.dtype,
            "z_dim": config.vae.z_dim,
        },
        "fps": 10.0,
        "diff_gain": 4.0,
        "summary": {
            "demo_num_clips": len(samples),
            "demo_psnr_mean": demo_psnr_mean,
            "demo_ssim_mean": demo_ssim_mean,
            "stats": stats.to_dict(),
        },
        "samples": [sample.to_dict() for sample in samples],
        "stats_indices": stats_indices,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path: Path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"wrote {report_path}")
    for sample in samples:
        cached_text: str = ""
        if sample.psnr_cached_latent is not None:
            cached_text = f" cached_PSNR={sample.psnr_cached_latent:.2f} dB"
        print(
            f"  [{sample.index:4d}] {sample.class_name:20s} "
            f"T={sample.frames:3d} latent={list(sample.latent_shape)} "
            f"PSNR={sample.psnr:6.2f} dB SSIM={sample.ssim:.4f}{cached_text}"
        )
    print(
        f"stats over {stats.num_clips} clips: "
        f"PSNR mean={stats.psnr_mean:.2f} median={stats.psnr_median:.2f} "
        f"min={stats.psnr_min:.2f} max={stats.psnr_max:.2f} dB | "
        f"SSIM mean={stats.ssim_mean:.4f} median={stats.ssim_median:.4f} "
        f"min={stats.ssim_min:.4f} max={stats.ssim_max:.4f}"
    )


if __name__ == "__main__":
    main()
