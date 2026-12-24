"""Classifier-free guidance（CFG）组合公式。"""

from __future__ import annotations

import torch


def apply_cfg(
    cond_velocity: torch.Tensor,
    uncond_velocity: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """CFG：v = v_uncond + s * (v_cond - v_uncond)。

    cond_velocity / uncond_velocity: [B, ...] 同 shape
    guidance_scale: s >= 0；s=1 退化为纯 cond，s=0 退化为纯 uncond
    -> [B, ...]
    """
    if cond_velocity.shape != uncond_velocity.shape:
        raise ValueError(
            "cond_velocity and uncond_velocity must have the same shape, "
            f"got {tuple(cond_velocity.shape)} vs {tuple(uncond_velocity.shape)}"
        )
    if guidance_scale < 0:
        raise ValueError(f"guidance_scale must be >= 0, got {guidance_scale}")
    return uncond_velocity + guidance_scale * (cond_velocity - uncond_velocity)
