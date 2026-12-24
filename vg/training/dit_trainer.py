"""DiTTrainer：flow matching 训练 DiT（AdamW + cosine + bf16/fp16 + EMA + checkpoint）。"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vg.config_types import ModelConfig, TrainingConfig
from vg.data.dataset import LatentDataset
from vg.interfaces.checkpoint import CheckpointStore
from vg.interfaces.logger import MetricsLogger
from vg.models.dit import DiT
from vg.models.flow import RectifiedFlow
from vg.training.ema import EMA
from vg.training.trainer import BaseTrainer
from vg.utils import get_logger

log = get_logger(__name__)

# 配置里的 precision 名称 -> (autocast dtype, 是否需要 GradScaler)
_AMP_MODES: dict[str, tuple[torch.dtype, bool]] = {
    "bf16": (torch.bfloat16, False),
    "fp16": (torch.float16, True),
    "fp32": (torch.float32, False),
}


class DiTTrainer(BaseTrainer):
    """在离线 latent/text cache 上训练 DiT（rectified flow MSE loss）。"""

    def __init__(
        self,
        config: TrainingConfig,
        model_config: ModelConfig,
        model: DiT,
        dataset: LatentDataset,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        ema: EMA,
        flow: RectifiedFlow,
        logger: MetricsLogger,
        checkpoint: CheckpointStore,
        device: torch.device,
        on_sample: Callable[[int], object] | None = None,
    ) -> None:
        super().__init__(config, logger, checkpoint, device)
        if len(dataset) < config.batch_size:
            raise ValueError(
                f"dataset has {len(dataset)} items, fewer than "
                f"batch_size={config.batch_size}"
            )
        self.model_config: ModelConfig = model_config
        self.model: DiT = model
        self.dataset: LatentDataset = dataset
        self.optimizer: torch.optim.Optimizer = optimizer
        self.scheduler: torch.optim.lr_scheduler.LRScheduler = scheduler
        self.ema: EMA = ema
        self.flow: RectifiedFlow = flow
        # 周期采样回调（由 factory 注入 PeriodicSampler；None 表示不采样）
        self._on_sample_fn: Callable[[int], object] | None = on_sample

        # AMP：bf16 不需要 scaler；fp16 需要；fp32 关闭 autocast
        amp_dtype, need_scaler = _AMP_MODES[config.precision]
        self._amp_dtype: torch.dtype = amp_dtype
        self._amp_enabled: bool = config.precision != "fp32" and device.type == "cuda"
        self._scaler: torch.amp.GradScaler | None = None
        if need_scaler and device.type == "cuda":
            self._scaler = torch.amp.GradScaler("cuda", enabled=True)

        # DataLoader：drop_last=True 保证每个 batch 都是固定大小
        generator: torch.Generator = torch.Generator().manual_seed(config.seed)
        self._loader: DataLoader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            generator=generator,
        )
        self._iterator: Iterator[dict[str, torch.Tensor]] | None = None
        self.model.train()

    def _on_sample(self, step: int) -> None:
        """sample_every 触发时调用注入的采样回调（如 PeriodicSampler）。"""
        if self._on_sample_fn is not None:
            self._on_sample_fn(step)

    def _autocast(self) -> AbstractContextManager[None]:
        """bf16/fp16 时返回 CUDA autocast 上下文；fp32 或 CPU 时为空上下文。"""
        if self._amp_enabled:
            return torch.amp.autocast("cuda", dtype=self._amp_dtype)
        return contextlib.nullcontext()

    def _setup(self) -> None:
        """启动时打印参数量、latent/token 数与 batch 形状（README §2.4）。"""
        num_params: int = sum(p.numel() for p in self.model.parameters())
        latent_shape: tuple[int, ...] = self.dataset.latent_shape
        log.info(
            f"DiT params={num_params:,} latent_shape={latent_shape} "
            f"tokens={self.model.num_tokens} "
            f"batch_size={self.config.batch_size} "
            f"precision={self.config.precision} device={self.device}"
        )

    def _next_batch(self) -> dict[str, torch.Tensor]:
        """取下一个 batch；epoch 用完自动重开。"""
        if self._iterator is None:
            self._iterator = iter(self._loader)
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._loader)
            return next(self._iterator)

    def _train_step(self, step: int) -> dict[str, float]:
        """一步 flow matching：x_t 插值 → 预测 velocity → MSE loss → 更新。"""
        step_start: float = time.perf_counter()
        batch: dict[str, torch.Tensor] = self._next_batch()
        latent: torch.Tensor = batch["latent"].to(self.device)  # [B, C, T, H, W]
        text_embed: torch.Tensor = batch["text_embed"].to(self.device)  # [B, L, D]
        text_mask: torch.Tensor = batch["text_mask"].to(self.device)  # [B, L] bool
        batch_size: int = latent.shape[0]

        # 采样 x0 ~ N(0, I) 与 t ~ U[0, 1]
        x0: torch.Tensor = torch.randn_like(latent)
        t: torch.Tensor = self.flow.sample_timesteps(batch_size, self.device)
        xt: torch.Tensor = self.flow.interpolate(x0, latent, t)
        target: torch.Tensor = self.flow.velocity(x0, latent)

        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            pred: torch.Tensor = self.model(xt, t, text_embed, text_mask)
            loss: torch.Tensor = self.flow.loss(pred, target)

        if self._scaler is not None and self._scaler.is_enabled():
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )
            self.optimizer.step()

        self.scheduler.step()
        self.ema.update(self.model)

        peak_vram_mb: float = (
            torch.cuda.max_memory_allocated() / (1024.0**2)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "loss": float(loss.detach().item()),
            "grad_norm": float(grad_norm),
            "lr": float(self.scheduler.get_last_lr()[0]),
            "step_time_s": float(time.perf_counter() - step_start),
            "peak_vram_mb": float(peak_vram_mb),
        }

    def _state_dict(self, step: int) -> dict[str, Any]:
        """checkpoint 状态：step + model / ema / optimizer / scheduler / scaler。"""
        state: dict[str, Any] = {
            "step": step,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        if self._scaler is not None and self._scaler.is_enabled():
            state["scaler"] = self._scaler.state_dict()
        return state

    def _load_state(self, state: dict[str, Any]) -> None:
        """恢复模型、EMA、优化器、调度器（以及 scaler）状态。"""
        self.model.load_state_dict(state["model"])
        if "ema" in state:
            self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if (
            self._scaler is not None
            and self._scaler.is_enabled()
            and "scaler" in state
        ):
            self._scaler.load_state_dict(state["scaler"])
        self.model.train()
