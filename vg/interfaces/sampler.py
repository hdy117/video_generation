"""Sampler interface."""

from __future__ import annotations

import torch
from typing import Protocol


class Sampler(Protocol):
    """从噪声 latent 采样生成 latent 的采样器。"""

    def sample(
        self,
        model: torch.nn.Module,
        noise: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        uncond_embeds: torch.Tensor | None = None,
        uncond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """noise [B, ...] -> 生成 latent [B, ...]。"""
        ...
