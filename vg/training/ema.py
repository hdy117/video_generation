"""模型参数的指数滑动平均（EMA）。"""

from __future__ import annotations

import torch
import torch.nn as nn


class EMA:
    """对 model 的 float 参数/缓冲做 EMA，用于更稳定的采样权重。

    shadow 始终保存在 CPU/原 device 的 float32 副本中（不参与梯度）。
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.decay: float = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        self._float_keys: set[str] = {
            name
            for name, value in self.shadow.items()
            if value.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """shadow = decay * shadow + (1 - decay) * param。"""
        for name, value in model.state_dict().items():
            shadow = self.shadow[name]
            if name in self._float_keys:
                shadow.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """把 shadow 写回 model（覆盖当前参数）。"""
        model.load_state_dict(self.shadow)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """返回 shadow 的 state_dict（用于 checkpoint）。"""
        return {name: value.clone() for name, value in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """从 checkpoint 恢复 shadow（保持现有 shadow 的 device）。"""
        if set(state.keys()) != set(self.shadow.keys()):
            raise ValueError("EMA state_dict keys do not match model")
        self.shadow = {
            name: value.detach().clone().to(device=self.shadow[name].device)
            for name, value in state.items()
        }
