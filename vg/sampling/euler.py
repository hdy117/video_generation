"""Euler ODE 采样器（rectified flow：从 t=0 的噪声积分到 t=1 的数据）。"""

from __future__ import annotations

import torch

from vg.models.flow import timestep_to_index
from vg.sampling.cfg import apply_cfg


class EulerSampler:
    """Euler 采样器：x_{t+dt} = x_t + dt * v_theta(x_t, t, c)。

    model 需满足：model(x [B, ...], t [B], text_embeds [B, L, D], text_mask) -> v [B, ...]
    num_steps: 积分步数（25–50）
    guidance_scale: CFG scale；<= 1 时不启用 CFG（只跑 cond 一路）
    """

    def __init__(self, num_steps: int = 25, guidance_scale: float = 4.0) -> None:
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        if guidance_scale < 0:
            raise ValueError(
                f"guidance_scale must be >= 0, got {guidance_scale}"
            )
        self.num_steps: int = int(num_steps)
        self.guidance_scale: float = float(guidance_scale)

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        noise: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        uncond_embeds: torch.Tensor | None = None,
        uncond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """从噪声积分到数据 latent。

        noise: [B, ...] 初始噪声（t=0）
        text_embeds: [B, L, D] cond 文本 embedding；text_mask: [B, L] 或 None
        uncond_embeds: [B, L, D] 或 None（启用 CFG 时必须给）
        -> [B, ...] 生成 latent（t=1）
        """
        if noise.ndim < 2:
            raise ValueError(
                f"noise must have a batch dim and feature dims, got {tuple(noise.shape)}"
            )
        batch: int = noise.shape[0]
        use_cfg: bool = self.guidance_scale > 1.0
        if use_cfg and uncond_embeds is None:
            raise ValueError("uncond_embeds is required when guidance_scale > 1.0")

        x: torch.Tensor = noise
        dt: float = 1.0 / self.num_steps
        t_total = getattr(model, "T_total", None)
        for index in range(self.num_steps):
            t_value: float = index * dt
            t_float: torch.Tensor = torch.full(
                (batch,), t_value, device=noise.device, dtype=torch.float32
            )
            t: torch.Tensor = (
                timestep_to_index(t_float, t_total)
                if t_total is not None
                else t_float
            )
            if use_cfg:
                assert uncond_embeds is not None
                x_in: torch.Tensor = torch.cat([x, x], dim=0)
                t_in: torch.Tensor = torch.cat([t, t], dim=0)
                text_in: torch.Tensor = torch.cat([text_embeds, uncond_embeds], dim=0)
                if text_mask is not None and uncond_mask is not None:
                    mask_in: torch.Tensor | None = torch.cat(
                        [text_mask, uncond_mask], dim=0
                    )
                else:
                    mask_in = None
                velocity: torch.Tensor = _forward_model(
                    model, x_in, t_in, text_in, mask_in
                )
                cond_velocity, uncond_velocity = velocity.chunk(2, dim=0)
                v: torch.Tensor = apply_cfg(
                    cond_velocity, uncond_velocity, self.guidance_scale
                )
            else:
                v = _forward_model(model, x, t, text_embeds, text_mask)
            x = x + dt * v
        return x


def _forward_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    text: torch.Tensor,
    text_mask: torch.Tensor | None,
) -> torch.Tensor:
    """模型有 inference 方法时走无梯度推理路径，否则直接 forward。"""
    inference = getattr(model, "inference", None)
    if callable(inference):
        return inference(x, t, text, text_mask)
    return model(x, t, text, text_mask)
