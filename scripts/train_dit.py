#!/usr/bin/env python
"""DiT flow matching 训练入口：parse config → build → run。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from vg.config import (
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vg.factory import build_dit_trainer, build_latent_dataset
from vg.utils import get_logger
from vg.utils.seed import seed_everything

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/train_dit.json")
# 周期采样解码用的 frozen Wan2.1 VAE 配置（与 latent cache 相同）
DEFAULT_WAN_VAE_CONFIG: Path = Path("configs/wan_vae.json")

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数（仅 --config，可选 --max-items 用于 smoke / overfit）。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="只用数据集前 N 条（overfit / smoke 用）",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="显式指定样本下标（逗号分隔），如 overfit gate 选 8 个不同类别",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="dit",
        choices=("dit", "dit_custom"),
        help="模型架构：dit（默认，adaLN-Zero）或 dit_custom（2 分支 SDPA + 共享 FFN + RoPE）",
    )
    return parser.parse_args()


def main() -> None:
    """加载配置、装配 DiTTrainer、跑训练并打印摘要。"""
    args: argparse.Namespace = parse_args()
    config = load_training_config(args.config)
    model_config = load_model_config(config.model_config)
    seed_everything(config.seed)
    device: torch.device = torch.device(config.device)

    indices: list[int] | None = (
        [int(token) for token in args.indices.split(",") if token.strip()]
        if args.indices
        else None
    )
    dataset = build_latent_dataset(
        config.data_dir,
        split="train",
        prompt_dropout=config.prompt_dropout,
        seed=config.seed,
        max_items=args.max_items,
        indices=indices,
    )
    wan_vae_config = (
        load_wan_vae_config(DEFAULT_WAN_VAE_CONFIG)
        if config.sample_every > 0 or config.eval_every > 0
        else None
    )
    trainer = build_dit_trainer(
        config,
        model_config,
        dataset,
        device,
        wan_vae_config=wan_vae_config,
        arch=args.arch,
    )
    report = trainer.fit()

    log.info(
        f"training done: steps={report.steps_completed} "
        f"last_loss={report.last_loss:.4f} "
        f"elapsed={report.elapsed_s:.1f}s "
        f"peak_vram={report.peak_vram_mb:.0f}MB "
        f"checkpoint={report.last_checkpoint}"
    )


if __name__ == "__main__":
    main()
