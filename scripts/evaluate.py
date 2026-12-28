#!/usr/bin/env python
"""DiT 评估入口：读训练配置与 checkpoint，算 test flow loss + 采样 + CLIPScore。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from vg.config import (
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vg.factory import (
    build_clip_image_encoder,
    build_euler_sampler,
    build_model,
    build_flow,
    build_latent_dataset,
    build_wan_vae,
)
from vg.training.evaluator import DiTEvaluator, EvalReport
from vg.utils import get_logger
from vg.utils.checkpoint import TorchCheckpointStore
from vg.utils.dtypes import resolve_autocast_dtype
from vg.utils.seed import seed_everything

# 默认配置（JSON，由 proto schema 约束）
DEFAULT_CONFIG: Path = Path("configs/train_dit.json")
# 评估时默认使用与缓存相同的 VAE / CLIP 权重（与 configs/latent_cache.json 一致）
DEFAULT_WAN_VAE_CONFIG: Path = Path("configs/wan_vae.json")
DEFAULT_CLIP_MODEL_DIR: Path = Path("ckpt/clip-vit-base-patch32")

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="checkpoint 路径；默认取 output_dir/checkpoints 下最新的 step_*.pt",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--classes",
        type=str,
        default="0,1",
        help="要采样评估的 class index 列表（逗号分隔），如 0,1,2",
    )
    parser.add_argument("--loss-batches", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10, help="Euler 采样步数")
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-eval-items", type=int, default=None, help="只用数据集前 N 条算 loss"
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="不解码视频 / 不算 CLIPScore（只算 flow loss）",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="model",
        choices=("model", "ema"),
        help="使用 checkpoint 里的 model 或 ema 权重",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="dit",
        choices=("dit", "dit_custom"),
        help="模型架构：dit（默认）或 dit_custom（需与训练时一致）",
    )
    return parser.parse_args()


def _resolve_checkpoint(
    explicit: Path | None, store: TorchCheckpointStore
) -> Path:
    """返回要加载的 checkpoint 路径（显式指定或最新）。"""
    if explicit is not None:
        return explicit
    latest: Path | None = store.latest()
    if latest is None:
        raise SystemExit(
            f"no checkpoint found under {store.directory}; train first or pass --checkpoint"
        )
    return latest


def main() -> None:
    """加载 checkpoint、评估并写出 eval_report.json。"""
    args: argparse.Namespace = parse_args()
    config = load_training_config(args.config)
    model_config = load_model_config(config.model_config)
    seed_everything(args.seed)
    device: torch.device = torch.device(config.device)

    # 模型 + checkpoint
    model = build_model(model_config, args.arch).to(device)
    store = TorchCheckpointStore(Path(config.output_dir) / "checkpoints")
    checkpoint_path: Path = _resolve_checkpoint(args.checkpoint, store)
    state = store.load(checkpoint_path)
    key: str = "ema" if args.weights == "ema" else "model"
    if key not in state:
        raise SystemExit(f"checkpoint {checkpoint_path} has no '{key}' weights")
    model.load_state_dict(state[key])
    model.eval()
    log.info(
        f"loaded checkpoint {checkpoint_path} (step={state.get('step')}, "
        f"weights={key})"
    )

    # 评估数据与采样器
    dataset = build_latent_dataset(
        config.data_dir, split=args.split, prompt_dropout=0.0, seed=config.seed,
        max_items=args.max_eval_items,
    )
    sampler = build_euler_sampler(
        num_steps=args.steps, guidance_scale=args.guidance_scale
    )
    flow = build_flow()

    # 可选组件：VAE 解码成视频 + CLIP 算 CLIPScore
    vae = None
    clip = None
    video_dir: Path | None = None
    if not args.skip_video:
        vae_config = load_wan_vae_config(DEFAULT_WAN_VAE_CONFIG)
        vae = build_wan_vae(vae_config)
        clip = build_clip_image_encoder(
            DEFAULT_CLIP_MODEL_DIR, device=config.device, dtype=vae.dtype
        )
        video_dir = Path(config.output_dir) / "eval_samples"
        video_dir.mkdir(parents=True, exist_ok=True)

    class_indices: list[int] = [
        int(token) for token in args.classes.split(",") if token.strip()
    ]
    if args.skip_video:
        class_indices = []

    eval_autocast: torch.dtype | None = (
        resolve_autocast_dtype(config.precision)
        if device.type == "cuda"
        else None
    )
    evaluator = DiTEvaluator(
        model,
        flow,
        sampler,
        vae=vae,
        clip=clip,
        device=device,
        autocast_dtype=eval_autocast,
    )
    report: EvalReport = evaluator.evaluate(
        dataset,
        class_indices=class_indices,
        seed=args.seed,
        loss_batches=args.loss_batches,
        loss_batch_size=min(4, config.batch_size),
        video_dir=video_dir,
    )

    report_path: Path = Path(config.output_dir) / "eval_report.json"
    # NaN/Inf 不是合法 JSON：load 时把常量替换成 None 再 dump 成 null
    payload = json.loads(
        json.dumps(report.to_dict()), parse_constant=lambda _: None
    )
    report_path.write_text(json.dumps(payload, indent=2))
    log.info(
        f"eval done: loss={report.loss:.4f} "
        f"clip_score={report.clip_score:.4f} "
        f"samples={report.num_samples} "
        f"report={report_path}"
    )
    print(f"eval report written to {report_path}")
    print(
        f"  loss={report.loss:.4f} clip_score={report.clip_score:.4f} "
        f"samples={report.num_samples}"
    )
    for item in report.samples:
        print(
            f"  class {item.class_index:2d} prompt={item.prompt!r} "
            f"clip_score={item.clip_score:.4f} video={item.video_path}"
        )


if __name__ == "__main__":
    main()
