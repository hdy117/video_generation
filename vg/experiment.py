"""实验运行器：experiments/exp_NNN_*.py 调用它，按同名 JSON 训练并记录元信息。

实验规范（见 README「实验规范」）：
- 每个实验一对同名文件：``experiments/exp_<序号>_<主要配置>.json`` + ``.py``
- 输出目录：``outputs/exp_<序号>_<主要配置>/``，目录名必须与配置文件名 stem 相同
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import torch

from vg.config import (
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vg.factory import build_dit_trainer, build_latent_dataset
from vg.training.trainer import TrainReport
from vg.utils import get_logger
from vg.utils.seed import seed_everything

log = get_logger(__name__)

# exp_<至少 3 位序号>_<小写字母/数字/下划线描述>
EXPERIMENT_NAME_PATTERN: re.Pattern[str] = re.compile(r"^exp_(\d{3,})_[a-z0-9_]+$")
# 周期采样解码用 frozen Wan2.1 VAE 配置
DEFAULT_WAN_VAE_CONFIG: Path = Path("configs/wan_vae.json")
SUPPORTED_ARCHS: tuple[str, ...] = ("dit", "dit_custom")


def validate_experiment_name(
    config_path: Path | str, output_dir: Path | str
) -> None:
    """校验实验命名规则；不合法直接抛 ValueError。"""
    stem: str = Path(config_path).stem
    if not EXPERIMENT_NAME_PATTERN.match(stem):
        raise ValueError(
            "experiment config name must match exp_<NNN>_<desc> "
            f"(lowercase letters/digits/underscore), got '{stem}'"
        )
    out: Path = Path(output_dir)
    if out.parent != Path("outputs"):
        raise ValueError(
            f"experiment output_dir must be directly under outputs/, got '{out}'"
        )
    if out.name != stem:
        raise ValueError(
            f"experiment output_dir must be outputs/{stem} (same as config name), "
            f"got '{out}'"
        )


def run_experiment(
    config_path: Path | str,
    *,
    arch: str = "dit",
    max_items: int | None = None,
    indices: Sequence[int] | None = None,
    sample_class_indices: Sequence[int] = (0, 6, 33, 45),
    sample_steps: int = 25,
    guidance_scale: float = 4.0,
) -> TrainReport:
    """按实验 JSON 装配 DiTTrainer 训练，返回 TrainReport。

    arch / max_items / indices 不属于 TrainingConfig（proto 严格校验），
    由实验脚本显式传入，并写入 output_dir/experiment.json 便于复现。
    """
    config_path = Path(config_path)
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(
            f"arch must be one of {SUPPORTED_ARCHS}, got {arch!r}"
        )
    config = load_training_config(config_path)
    validate_experiment_name(config_path, config.output_dir)
    model_config = load_model_config(config.model_config)
    seed_everything(config.seed)
    device: torch.device = torch.device(config.device)

    dataset = build_latent_dataset(
        config.data_dir,
        split="train",
        prompt_dropout=config.prompt_dropout,
        seed=config.seed,
        max_items=max_items,
        indices=indices,
    )
    wan_vae_config = (
        load_wan_vae_config(DEFAULT_WAN_VAE_CONFIG)
        if config.sample_every > 0
        else None
    )
    trainer = build_dit_trainer(
        config,
        model_config,
        dataset,
        device,
        wan_vae_config=wan_vae_config,
        sample_class_indices=sample_class_indices,
        sample_steps=sample_steps,
        guidance_scale=guidance_scale,
        arch=arch,
    )

    output_dir: Path = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {
        "experiment": config_path.stem,
        "config": str(config_path),
        "arch": arch,
        "model_config": str(config.model_config),
        "steps": config.steps,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "max_items": max_items,
        "indices": list(indices) if indices is not None else None,
    }
    meta_path: Path = output_dir / "experiment.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    report: TrainReport = trainer.fit()
    meta.update(
        {
            "steps_completed": report.steps_completed,
            "last_loss": report.last_loss,
            "elapsed_s": report.elapsed_s,
            "peak_vram_mb": report.peak_vram_mb,
            "last_checkpoint": report.last_checkpoint,
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info(
        f"experiment {config_path.stem} done: steps={report.steps_completed} "
        f"last_loss={report.last_loss:.4f} elapsed={report.elapsed_s:.1f}s "
        f"peak_vram={report.peak_vram_mb:.0f}MB "
        f"output={output_dir} "
        f"tensorboard={output_dir / 'tensorboard'}"
    )
    return report
