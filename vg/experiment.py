"""实验运行器：experiments/exp_NNN_*.py 调用它，按同名 JSON 训练并记录元信息。

实验规范（见 README「实验规范」）：
- 每个实验一对同名文件：``experiments/exp_<序号>_<主要配置>.json`` + ``.py``
- 输出目录：``outputs/exp_<序号>_<主要配置>/``，目录名必须与配置文件名 stem 相同
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import torch

from vg.config import (
    ModelConfig,
    TrainingConfig,
    load_model_config,
    load_training_config,
    load_wan_vae_config,
)
from vg.data.dataset import LatentDataset
from vg.factory import (
    build_clip_image_encoder,
    build_dit_trainer,
    build_euler_sampler,
    build_flow,
    build_latent_dataset,
    build_model,
    build_wan_vae,
)
from vg.models.clip_image_encoder import ClipImageEncoder
from vg.models.flow import RectifiedFlow
from vg.models.wan_vae import WanVaeAdapter
from vg.sampling.euler import EulerSampler
from vg.training.evaluator import EvalReport, run_full_eval
from vg.training.trainer import TrainReport
from vg.utils import get_logger
from vg.utils.checkpoint import TorchCheckpointStore
from vg.utils.dtypes import resolve_autocast_dtype
from vg.utils.seed import seed_everything

log = get_logger(__name__)

# exp_<至少 3 位序号>_<小写字母/数字/下划线描述>
EXPERIMENT_NAME_PATTERN: re.Pattern[str] = re.compile(r"^exp_(\d{3,})_[a-z0-9_]+$")
# 周期采样/评估解码用 frozen Wan2.1 VAE 配置与 CLIP 目录
DEFAULT_WAN_VAE_CONFIG: Path = Path("configs/wan_vae.json")
DEFAULT_CLIP_MODEL_DIR: Path = Path("ckpt/clip-vit-base-patch32")
SUPPORTED_ARCHS: tuple[str, ...] = ("dit_custom",)
# 实验规范要求的评估 / checkpoint 间隔（每 2k 步 eval 并保存 ckpt；
# 高频评估实验允许每 200 步 eval，如 exp_007）
REQUIRED_EVAL_EVERY: int = 2000
FREQUENT_EVAL_EVERY: int = 200
# 中等步数实验（如 exp_013 总 4k 步）允许每 1000 步 eval
MEDIUM_EVAL_EVERY: int = 1000
ALLOWED_EVAL_EVERY: tuple[int, ...] = (
    REQUIRED_EVAL_EVERY,
    MEDIUM_EVAL_EVERY,
    FREQUENT_EVAL_EVERY,
)
REQUIRED_CHECKPOINT_EVERY: int = 2000
# 短实验（如 exp_008 总 1000 步）允许每 500 步保存 ckpt；中等步数实验允许每 1000 步
ALLOWED_CHECKPOINT_EVERY: tuple[int, ...] = (
    REQUIRED_CHECKPOINT_EVERY,
    MEDIUM_EVAL_EVERY,
    500,
)


def validate_experiment_config(config: TrainingConfig) -> None:
    """校验实验配置是否符合评估规范。

    - 启用周期评估的实验（eval_every > 0）：eval_every 必须为 2000（常规）
      或 200（高频评估），checkpoint_every 为 2000（常规）或 500（短实验）、
      sample_every=0。
    - 旧实验（eval_every=0，如 exp_001/exp_002）保持兼容，不做限制。
    """
    if config.eval_every <= 0:
        return
    if config.eval_every not in ALLOWED_EVAL_EVERY:
        raise ValueError(
            f"experiment spec requires eval_every in {ALLOWED_EVAL_EVERY}, "
            f"got {config.eval_every}"
        )
    if config.checkpoint_every not in ALLOWED_CHECKPOINT_EVERY:
        raise ValueError(
            f"experiment spec requires checkpoint_every in "
            f"{ALLOWED_CHECKPOINT_EVERY}, got {config.checkpoint_every}"
        )
    if config.sample_every != 0:
        raise ValueError(
            f"experiment spec requires sample_every=0 (videos come from eval), "
            f"got {config.sample_every}"
        )
    # 轻量 test loss：每个 batch（每步）一次，子集大小 = batch_size（0 表示自动取 batch_size）
    if config.test_loss_every > 0:
        if config.test_loss_every != 1:
            raise ValueError(
                "experiment spec requires test_loss_every=1 (every batch), "
                f"got {config.test_loss_every}"
            )
        if config.test_loss_samples not in (0, config.batch_size):
            raise ValueError(
                "experiment spec requires test_loss_samples=0 (use batch_size) "
                f"or batch_size={config.batch_size}, "
                f"got {config.test_loss_samples}"
            )


def _report_summary(report: EvalReport) -> dict[str, object]:
    """把 EvalReport 转成可写 JSON 的摘要（NaN → null）。"""
    return {
        "loss": report.loss if math.isfinite(report.loss) else None,
        "clip_score": (
            report.clip_score if math.isfinite(report.clip_score) else None
        ),
        "num_samples": report.num_samples,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    model_config: ModelConfig,
    arch: str,
    test_dataset: LatentDataset,
    vae: WanVaeAdapter,
    clip: ClipImageEncoder,
    flow: RectifiedFlow,
    sampler: EulerSampler,
    device: torch.device,
    seed: int,
    autocast_dtype: torch.dtype | None = None,
    class_indices: Sequence[int] | None = None,
) -> EvalReport:
    """独立评估一个 checkpoint（model 权重）：全类 1 视频/类 + flow loss + CLIPScore。

    输出 output_dir/{class_XX.mp4, report.json}。
    """
    checkpoint_path = Path(checkpoint_path)
    store = TorchCheckpointStore(checkpoint_path.parent)
    state: dict[str, object] = store.load(checkpoint_path)
    if "model" not in state:
        raise ValueError(f"checkpoint {checkpoint_path} has no 'model' weights")
    model: torch.nn.Module = build_model(model_config, arch).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    step_obj = state.get("step")
    step: int | None = int(step_obj) if isinstance(step_obj, int) else None
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_full_eval(
        model,
        flow,
        sampler,
        test_dataset,
        output_dir,
        vae=vae,
        clip=clip,
        device=device,
        seed=seed,
        step=step,
        autocast_dtype=autocast_dtype,
        class_indices=class_indices,
    )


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
    arch: str = "dit_custom",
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
    validate_experiment_config(config)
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
        if config.sample_every > 0 or config.eval_every > 0
        else None
    )
    # 训练用哪些类别，eval / test loss 就只用哪些类别（不再每次全量 51 类）
    eval_classes: tuple[int, ...] = dataset.class_indices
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
        eval_class_indices=eval_classes,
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
        "eval_class_indices": list(eval_classes),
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
            "best_step": trainer.best_step,
            "best_loss": trainer.best_loss,
            "best_checkpoint": trainer.best_checkpoint,
        }
    )
    # 新评估规范：训练后单独 eval best checkpoint 一次 + 最后 eval 一次
    if config.eval_every > 0:
        assert wan_vae_config is not None
        test_dataset: LatentDataset = build_latent_dataset(
            config.data_dir,
            split="test",
            prompt_dropout=0.0,
            seed=config.seed,
            labels=eval_classes,
        )
        vae: WanVaeAdapter = build_wan_vae(wan_vae_config)
        clip: ClipImageEncoder = build_clip_image_encoder(
            DEFAULT_CLIP_MODEL_DIR, device=str(device), dtype=torch.bfloat16
        )
        flow: RectifiedFlow = build_flow()
        sampler: EulerSampler = build_euler_sampler(
            num_steps=sample_steps, guidance_scale=guidance_scale
        )
        eval_autocast: torch.dtype | None = (
            resolve_autocast_dtype(config.precision)
            if device.type == "cuda"
            else None
        )
        # 1) best checkpoint 单独 eval 一次
        if (
            trainer.best_checkpoint is not None
            and Path(trainer.best_checkpoint).is_file()
        ):
            best_dir: Path = output_dir / "eval_best"
            best_report: EvalReport = evaluate_checkpoint(
                Path(trainer.best_checkpoint),
                best_dir,
                model_config=model_config,
                arch=arch,
                test_dataset=test_dataset,
                vae=vae,
                clip=clip,
                flow=flow,
                sampler=sampler,
                device=device,
                seed=config.seed,
                autocast_dtype=eval_autocast,
                class_indices=eval_classes,
            )
            meta["eval_best"] = {
                **_report_summary(best_report),
                "step": trainer.best_step,
                "checkpoint": trainer.best_checkpoint,
                "dir": str(best_dir),
            }
            log.info(
                f"eval_best (step {trainer.best_step}): "
                f"loss={best_report.loss:.4f} "
                f"clip_score={best_report.clip_score:.4f} -> {best_dir}"
            )
        else:
            log.warning(
                "no best checkpoint produced (no eligible eval after steps/2)"
            )
        # 2) 最后 eval 一次（final checkpoint）
        final_ckpt: Path = output_dir / "checkpoints" / f"step_{config.steps}.pt"
        if not final_ckpt.is_file():
            latest: Path | None = TorchCheckpointStore(
                final_ckpt.parent
            ).latest()
            if latest is None:
                raise FileNotFoundError(
                    f"no final checkpoint found under {final_ckpt.parent}"
                )
            final_ckpt = latest
        final_dir: Path = output_dir / "eval_final"
        final_report: EvalReport = evaluate_checkpoint(
            final_ckpt,
            final_dir,
            model_config=model_config,
            arch=arch,
            test_dataset=test_dataset,
            vae=vae,
            clip=clip,
            flow=flow,
            sampler=sampler,
            device=device,
            seed=config.seed,
            autocast_dtype=eval_autocast,
            class_indices=eval_classes,
        )
        meta["eval_final"] = {
            **_report_summary(final_report),
            "checkpoint": str(final_ckpt),
            "dir": str(final_dir),
        }
        log.info(
            f"eval_final: loss={final_report.loss:.4f} "
            f"clip_score={final_report.clip_score:.4f} -> {final_dir}"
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
