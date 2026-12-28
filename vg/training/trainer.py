"""BaseTrainer：训练循环模板方法（fit 负责循环 / 日志 / checkpoint，子类实现钩子）。"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vg.config_types import TrainingConfig
from vg.interfaces.checkpoint import CheckpointStore
from vg.interfaces.logger import MetricsLogger
from vg.utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class TrainReport:
    """一次训练运行的摘要。"""

    output_dir: str
    steps_completed: int
    last_loss: float
    elapsed_s: float
    peak_vram_mb: float
    last_checkpoint: str | None


class BaseTrainer(ABC):
    """模板方法：fit() 做 resume → 循环 _train_step → log → checkpoint → report。

    子类实现：_train_step(step)、_state_dict(step)、_load_state(state)；
    可选覆盖 _setup()（打印启动信息）。
    """

    def __init__(
        self,
        config: TrainingConfig,
        logger: MetricsLogger,
        checkpoint: CheckpointStore,
        device: torch.device,
    ) -> None:
        self.config: TrainingConfig = config
        self.logger: MetricsLogger = logger
        self.checkpoint: CheckpointStore = checkpoint
        self.device: torch.device = device
        self._peak_vram_mb: float = 0.0
        self._last_checkpoint: str | None = None

    @abstractmethod
    def _train_step(self, step: int) -> dict[str, float]:
        """执行一步训练并返回指标字典（至少含 loss）。"""

    @abstractmethod
    def _state_dict(self, step: int) -> dict[str, Any]:
        """返回要写入 checkpoint 的完整状态。"""

    @abstractmethod
    def _load_state(self, state: dict[str, Any]) -> None:
        """从 checkpoint 字典恢复训练状态。"""

    def _setup(self) -> None:
        """启动时的额外动作（如打印参数量）；默认无。"""

    def _resolve_resume(self) -> Path | None:
        """resume 路径：仅当配置显式给了 resume_from 才续跑。"""
        if self.config.resume_from is not None:
            return Path(self.config.resume_from)
        return None

    def _should_checkpoint(self, step: int) -> bool:
        """checkpoint 时机：每 checkpoint_every 步，以及最后一步。"""
        if step == self.config.steps:
            return True
        every: int = int(self.config.checkpoint_every)
        return every > 0 and step % every == 0

    def _should_sample(self, step: int) -> bool:
        """采样时机：每 sample_every 步；sample_every <= 0 表示关闭。"""
        every: int = int(self.config.sample_every)
        if every <= 0:
            return False
        return step == self.config.steps or step % every == 0

    def _on_sample(self, step: int) -> None:
        """周期采样的钩子；默认无操作，子类按需覆盖。"""

    def _should_eval(self, step: int) -> bool:
        """评估时机：每 eval_every 步，以及最后一步；eval_every <= 0 表示关闭。"""
        every: int = int(self.config.eval_every)
        if every <= 0:
            return False
        return step == self.config.steps or step % every == 0

    def _on_eval(self, step: int) -> None:
        """周期评估的钩子；默认无操作，子类按需覆盖。"""

    def _should_test_loss(self, step: int) -> bool:
        """轻量 test loss 记录时机：每 test_loss_every 步 + 最后一步；<=0 关闭。"""
        every: int = int(self.config.test_loss_every)
        if every <= 0:
            return False
        return step == self.config.steps or step % every == 0

    def _on_test_loss(self, step: int) -> None:
        """轻量 test loss 记录的钩子；默认无操作，子类按需覆盖。"""

    def fit(self) -> TrainReport:
        """运行训练循环，返回 TrainReport。"""
        self._setup()
        start_time: float = time.perf_counter()
        start_step: int = 0
        resume_path: Path | None = self._resolve_resume()
        if resume_path is not None:
            state: dict[str, Any] = self.checkpoint.load(resume_path)
            self._load_state(state)
            start_step = int(state.get("step", 0))
            log.info(f"resumed from {resume_path} at step {start_step}")

        last_loss: float = float("nan")
        log_every: int = 1 if self.config.steps <= 20 else 100
        for step in range(start_step + 1, self.config.steps + 1):
            metrics: dict[str, float] = self._train_step(step)
            last_loss = float(metrics.get("loss", last_loss))
            self.logger.log(step, metrics)
            if self.device.type == "cuda":
                self._peak_vram_mb = max(
                    self._peak_vram_mb,
                    torch.cuda.max_memory_allocated() / (1024.0**2),
                )
            if step == 1 or step % log_every == 0 or step == self.config.steps:
                log.info(
                    f"step {step}/{self.config.steps} "
                    f"loss={last_loss:.4f} "
                    f"grad_norm={metrics.get('grad_norm', 0.0):.3f} "
                    f"lr={metrics.get('lr', 0.0):.2e} "
                    f"step_time={metrics.get('step_time_s', 0.0):.3f}s "
                    f"peak_vram={metrics.get('peak_vram_mb', 0.0):.0f}MB"
                )
            if self._should_checkpoint(step):
                path: Path = self.checkpoint.save(self._state_dict(step), step)
                self._last_checkpoint = str(path)
                log.info(f"saved checkpoint: {path}")
            if self._should_sample(step):
                self._on_sample(step)
            if self._should_eval(step):
                self._on_eval(step)
            if self._should_test_loss(step):
                self._on_test_loss(step)

        self.logger.close()
        elapsed_s: float = time.perf_counter() - start_time
        steps_completed: int = self.config.steps - start_step
        return TrainReport(
            output_dir=str(self.config.output_dir),
            steps_completed=steps_completed,
            last_loss=last_loss,
            elapsed_s=elapsed_s,
            peak_vram_mb=self._peak_vram_mb,
            last_checkpoint=self._last_checkpoint,
        )
