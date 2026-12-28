"""Rectified flow / flow matching 工具：插值、velocity target、MSE loss。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def timestep_to_index(t: torch.Tensor, t_total: int) -> torch.Tensor:
    """把连续时间步 t ∈ [0, 1] 量化成离散索引 long [B]（0..t_total-1）。"""
    if t_total <= 0:
        raise ValueError(f"t_total must be positive, got {t_total}")
    return (t.float() * t_total).long().clamp(0, t_total - 1)


class RectifiedFlow:
    """Rectified flow：x_t = (1 - t) x_0 + t x_1，目标 velocity v = x_1 - x_0。

    x0: 噪声 latent [B, ...] ~ N(0, I)
    x1: 数据 latent [B, ...]
    t:  时间步 [B]，取值 [0, 1]
    """

    def sample_timesteps(
        self,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """均匀采样 t ~ U[0, 1]。返回 float32 [B]。"""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return torch.rand(batch_size, device=device, generator=generator)

    @staticmethod
    def interpolate(
        x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """插值 x_t = (1 - t) * x0 + t * x1。

        x0 / x1: [B, ...]；t: [B]（broadcast 成 [B, 1, ..., 1]）
        -> [B, ...]
        """
        if x0.shape != x1.shape:
            raise ValueError(
                f"x0 and x1 must have the same shape, got {tuple(x0.shape)} "
                f"vs {tuple(x1.shape)}"
            )
        if t.ndim != 1 or t.shape[0] != x0.shape[0]:
            raise ValueError(
                f"t must be [B] with B={x0.shape[0]}, got {tuple(t.shape)}"
            )
        t_view: torch.Tensor = t.view(-1, *([1] * (x0.ndim - 1))).to(x0.dtype)
        return (1.0 - t_view) * x0 + t_view * x1

    @staticmethod
    def velocity(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """目标 velocity v = x1 - x0（[B, ...]）。"""
        if x0.shape != x1.shape:
            raise ValueError(
                f"x0 and x1 must have the same shape, got {tuple(x0.shape)} "
                f"vs {tuple(x1.shape)}"
            )
        return x1 - x0

    @staticmethod
    def loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """flow matching MSE loss（标量）。"""
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target must have the same shape, got {tuple(pred.shape)} "
                f"vs {tuple(target.shape)}"
            )
        return F.mse_loss(pred.float(), target.float())
