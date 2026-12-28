"""DiTTrainer：flow matching 训练 DiT（AdamW + cosine + bf16/fp16 + EMA + checkpoint）。"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, get_worker_info

from vg.config_types import ModelConfig, TrainingConfig
from vg.data.dataset import LatentDataset
from vg.interfaces.checkpoint import CheckpointStore
from vg.interfaces.logger import MetricsLogger
from vg.models.dit_custom import DiTCustom
from vg.models.flow import RectifiedFlow, timestep_to_index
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


def _worker_init_fn(worker_id: int) -> None:
    """DataLoader worker 初始化：每个 worker 1 个 CPU 线程 + 独立 dataset RNG。

    独立 RNG 避免 4 个 worker 持有相同 dropout 序列导致同 batch 内 dropout 相关。
    """
    torch.set_num_threads(1)
    info = get_worker_info()
    if info is None:
        return
    reseed = getattr(info.dataset, "reseed", None)
    if callable(reseed):
        # torch.initial_seed() 由 DataLoader 的 generator(base=config.seed) 派生，可复现
        reseed((int(torch.initial_seed()) + worker_id) % (2**31 - 1))


class DiTTrainer(BaseTrainer):
    """在离线 latent/text cache 上训练 DiT（rectified flow MSE loss）。"""

    def __init__(
        self,
        config: TrainingConfig,
        model_config: ModelConfig,
        model: DiTCustom,
        dataset: LatentDataset,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        ema: EMA,
        flow: RectifiedFlow,
        logger: MetricsLogger,
        checkpoint: CheckpointStore,
        device: torch.device,
        on_sample: Callable[[int], object] | None = None,
        on_eval: Callable[[int], Mapping[str, float]] | None = None,
        on_test_loss: Callable[[int], float] | None = None,
    ) -> None:
        super().__init__(config, logger, checkpoint, device)
        if len(dataset) < config.batch_size:
            raise ValueError(
                f"dataset has {len(dataset)} items, fewer than "
                f"batch_size={config.batch_size}"
            )
        self.model_config: ModelConfig = model_config
        self.model: DiTCustom = model
        self.dataset: LatentDataset = dataset
        self.optimizer: torch.optim.Optimizer = optimizer
        self.scheduler: torch.optim.lr_scheduler.LRScheduler = scheduler
        self.ema: EMA = ema
        self.flow: RectifiedFlow = flow
        # 周期采样回调（由 factory 注入 PeriodicSampler；None 表示不采样）
        self._on_sample_fn: Callable[[int], object] | None = on_sample
        # 周期评估回调（由 factory 注入 TrainingEvaluator；None 表示不评估）
        self._on_eval_fn: Callable[[int], Mapping[str, float]] | None = on_eval
        # 轻量 test loss 回调（由 factory 注入 TestLossTracker；None 表示不记录）
        self._on_test_loss_fn: Callable[[int], float] | None = on_test_loss
        # best checkpoint 追踪（只在总步数过半后的 eval 里判定，指标为 eval loss 最低）
        self.best_step: int | None = None
        self.best_loss: float | None = None
        self.best_clip_score: float | None = None
        self.best_checkpoint: str | None = None

        # AMP：bf16 不需要 scaler；fp16 需要；fp32 关闭 autocast
        amp_dtype, need_scaler = _AMP_MODES[config.precision]
        self._amp_dtype: torch.dtype = amp_dtype
        self._amp_enabled: bool = config.precision != "fp32" and device.type == "cuda"
        self._scaler: torch.amp.GradScaler | None = None
        if need_scaler and device.type == "cuda":
            self._scaler = torch.amp.GradScaler("cuda", enabled=True)

        # CPU 侧 DataLoader collate 用 torch.stack：OpenMP 线程过多（如默认 24）时
        # 线程自旋会把 ~1ms 的 stack 拖到 ~0.6 s/step，GPU 长时间空转。
        # 训练时限制 CPU intra-op 线程数（若环境已设更小值则尊重环境）。
        torch.set_num_threads(min(4, torch.get_num_threads()))

        # DataLoader：drop_last=True 保证每个 batch 都是固定大小。
        # CUDA 训练时：4 个 worker 并发预取 + pin_memory（batch 在 worker 里 collate，
        # 主线程只负责异步 H2D）；CPU 单元测试保持 num_workers=0。
        use_cuda: bool = device.type == "cuda"
        self._use_cuda: bool = use_cuda
        self._batch_keys: tuple[str, ...] = (
            "latent",
            "text_embed",
            "text_mask",
            "valid_frames",
        )
        num_workers: int = 4 if use_cuda else 0
        generator: torch.Generator = torch.Generator().manual_seed(config.seed)
        if num_workers > 0:
            self._loader = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=2,
                worker_init_fn=_worker_init_fn,
                generator=generator,
            )
        else:
            self._loader = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,
                generator=generator,
            )
        self._iterator: Iterator[dict[str, torch.Tensor]] | None = None

        # GPU 侧下一 batch 预取：独立 copy stream 提前异步 H2D，
        # 与当前 step 的 forward/backward 计算重叠。
        self._copy_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if use_cuda else None
        )
        self._pending_gpu: dict[str, torch.Tensor] | None = None
        self._pending_event: torch.cuda.Event | None = None
        # pinned CPU tensor 引用必须保活到对应 H2D 完成，避免 host 内存提前复用
        self._pending_cpu_refs: dict[str, torch.Tensor] | None = None
        self._active_cpu_refs: dict[str, torch.Tensor] | None = None
        self.model.train()

    def _on_sample(self, step: int) -> None:
        """sample_every 触发时调用注入的采样回调（如 PeriodicSampler）。"""
        if self._on_sample_fn is not None:
            self._on_sample_fn(step)

    def _on_test_loss(self, step: int) -> None:
        """test_loss_every 触发时调用轻量 test flow loss 记录回调。"""
        if self._on_test_loss_fn is not None:
            self._on_test_loss_fn(step)

    def _on_eval(self, step: int) -> None:
        """eval_every 触发时调用评估回调，并更新 best checkpoint。

        规范：只有总步数过半以后（step > steps / 2）的 eval 才参与 best 判定，
        以 eval loss 最低为 best；best 状态写入 checkpoints/best.pt 与 best.json。
        """
        if self._on_eval_fn is None:
            return
        metrics: Mapping[str, float] = self._on_eval_fn(step)
        loss: float = float(metrics.get("loss", float("nan")))
        clip_score: float = float(metrics.get("clip_score", float("nan")))
        if step * 2 <= self.config.steps:
            log.info(
                f"eval step {step}: loss={loss:.4f} "
                f"(not eligible for best: step <= steps/2="
                f"{self.config.steps / 2:g})"
            )
            return
        if not math.isfinite(loss):
            log.warning(
                f"eval step {step}: non-finite loss={loss}, skip best update"
            )
            return
        if self.best_loss is not None and loss >= self.best_loss:
            log.info(
                f"eval step {step}: loss={loss:.4f} >= "
                f"best_loss={self.best_loss:.4f} (best step {self.best_step})"
            )
            return
        self.best_step = step
        self.best_loss = loss
        self.best_clip_score = clip_score if math.isfinite(clip_score) else None
        best_path: Path = self.checkpoint.save_named(self._state_dict(step), "best")
        self.best_checkpoint = str(best_path)
        payload: dict[str, object] = {
            "step": step,
            "loss": loss,
            "clip_score": self.best_clip_score,
        }
        best_json: Path = Path(self.config.output_dir) / "best.json"
        best_json.parent.mkdir(parents=True, exist_ok=True)
        best_json.write_text(json.dumps(payload, indent=2))
        log.info(
            f"new best checkpoint at step {step}: loss={loss:.4f} "
            f"clip_score={clip_score:.4f} -> {best_path}"
        )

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

    def _start_prefetch(self) -> None:
        """取下一 batch 并在 copy stream 上异步 H2D，记录 event（不阻塞计算流）。"""
        assert self._copy_stream is not None
        batch_cpu: dict[str, torch.Tensor] = self._next_batch()
        with torch.cuda.stream(self._copy_stream):
            batch_gpu: dict[str, torch.Tensor] = {
                key: batch_cpu[key].to(self.device, non_blocking=True)
                for key in self._batch_keys
            }
            event: torch.cuda.Event = torch.cuda.Event()
            event.record(self._copy_stream)
        self._pending_gpu = batch_gpu
        self._pending_event = event
        self._pending_cpu_refs = {key: batch_cpu[key] for key in self._batch_keys}

    def _take_batch(self) -> dict[str, torch.Tensor]:
        """返回当前 batch（已搬到 device），并预取下一 batch 到 GPU。"""
        if not self._use_cuda:
            batch_cpu: dict[str, torch.Tensor] = self._next_batch()
            return {
                key: batch_cpu[key].to(self.device) for key in self._batch_keys
            }
        if self._pending_gpu is None or self._pending_event is None:
            self._start_prefetch()
        assert self._pending_gpu is not None
        assert self._pending_event is not None
        batch_gpu: dict[str, torch.Tensor] = self._pending_gpu
        event: torch.cuda.Event = self._pending_event
        in_use_cpu_refs: dict[str, torch.Tensor] | None = self._pending_cpu_refs
        self._pending_gpu = None
        self._pending_event = None
        self._pending_cpu_refs = None

        current_stream: torch.cuda.Stream = torch.cuda.current_stream(self.device)
        # default stream 等 copy stream 完成当前 batch 的 H2D
        current_stream.wait_event(event)
        for tensor in batch_gpu.values():
            tensor.record_stream(current_stream)
        # 立即发起下一个 batch 的异步 H2D（与当前 step 计算重叠）
        self._start_prefetch()
        # 保活当前 batch 的 pinned CPU 引用（下一步开始时才释放）
        self._active_cpu_refs = in_use_cpu_refs
        return batch_gpu

    def _train_step(self, step: int) -> dict[str, float]:
        """一步 flow matching：x_t 插值 → 预测 velocity → MSE loss → 更新。"""
        step_start: float = time.perf_counter()
        batch: dict[str, torch.Tensor] = self._take_batch()
        latent: torch.Tensor = batch["latent"]  # [B, C, T, H, W]
        text_embed: torch.Tensor = batch["text_embed"]  # [B, L, D]
        text_mask: torch.Tensor = batch["text_mask"]  # [B, L] bool
        batch_size: int = latent.shape[0]
        valid_frames: torch.Tensor = batch["valid_frames"]  # [B] int64
        latent_frames: int = int(latent.shape[2])

        # 可变长度 clip：存在尾部 padding 时构造 latent mask（True = 有效帧）
        latent_mask: torch.Tensor | None = None
        if bool((valid_frames < latent_frames).any().item()):
            latent_mask = (
                torch.arange(latent_frames, device=self.device).unsqueeze(0)
                < valid_frames.to(self.device).unsqueeze(1)
            )  # [B, T_latent] bool

        # 采样 x0 ~ N(0, I) 与 t ~ U[0, 1]；模型输入 T 为离散 long 索引
        x0: torch.Tensor = torch.randn_like(latent)
        t: torch.Tensor = self.flow.sample_timesteps(batch_size, self.device)
        xt: torch.Tensor = self.flow.interpolate(x0, latent, t)
        target: torch.Tensor = self.flow.velocity(x0, latent)
        t_total = getattr(self.model, "T_total", None)
        T: torch.Tensor = (
            timestep_to_index(t, t_total) if t_total is not None else t
        )

        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            if latent_mask is None:
                pred: torch.Tensor = self.model(xt, T, text_embed, text_mask)
                loss: torch.Tensor = self.flow.loss(pred, target)
            else:
                pred = self.model(
                    xt, T, text_embed, text_mask, latent_mask=latent_mask
                )
                # masked MSE：只统计有效 latent 帧
                diff: torch.Tensor = (pred.float() - target.float()) ** 2
                frame_mask: torch.Tensor = latent_mask[:, None, :, None, None]
                denom: torch.Tensor = (
                    frame_mask.sum()
                    * pred.shape[1]
                    * pred.shape[3]
                    * pred.shape[4]
                ).clamp(min=1)
                loss = (diff * frame_mask).sum() / denom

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
