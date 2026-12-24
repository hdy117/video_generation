"""DiT（Diffusion Transformer）：patchify → DiTBlock × N → unpatchify。

输入 latent:  [B, in_channels, T, H, W]（Wan2.1 VAE 输出，如 [B,16,13,15,20]）
时间步 t:     [B] float in [0, 1]
文本条件:     text_embeds [B, L, text_dim] + text_mask [B, L]（可选）
输出 velocity:[B, in_channels, T, H, W]（与输入同 shape）

patch 1×2×2 时：H=15 pad 到 16 → token 网格 13×8×10 = 1,040，patch dim 64。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vg.config_types import ModelConfig
from vg.models.adaln import AdaLNModulation, modulate
from vg.models.dit_block import DiTBlock


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """连续时间步 t [B] ∈ [0, 1] -> 正弦编码 [B, dim]（dim 必须为偶数）。"""
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be a positive even number, got {dim}")
    half: int = dim // 2
    freqs: torch.Tensor = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    args: torch.Tensor = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class DiT(nn.Module):
    """Text-conditional DiT，预测 rectified flow 的 velocity。

    x:           [B, in_channels, T, H, W]（如 [B,16,13,15,20]）
    t:           [B] float in [0, 1]
    text_embeds: [B, L, text_dim]（CLIP 文本 hidden states，如 [B,77,512]）
    text_mask:   None 或 [B, L]（1/True = 有效 token，0/False = padding）
    ->           [B, in_channels, T, H, W]
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config: ModelConfig = config
        self.in_channels: int = config.in_channels
        self.patch_size: tuple[int, int, int] = (
            config.patch_size_t,
            config.patch_size_h,
            config.patch_size_w,
        )
        self.dim: int = config.dim
        self.latent_shape: tuple[int, int, int] = (
            config.latent_frames,
            config.latent_height,
            config.latent_width,
        )
        self.patch_dim: int = (
            config.in_channels
            * config.patch_size_t
            * config.patch_size_h
            * config.patch_size_w
        )

        # 计算 pad 后的 token 网格 (T', H', W') 与 token 总数 N
        # 例：latent (13, 15, 20)，patch (1, 2, 2) -> pad 后 latent (13, 16, 20)
        #     -> token 网格 (13, 8, 10) = 1,040 tokens
        self.grid_shape: tuple[int, int, int] = tuple(
            self._padded_size(size, patch) // patch
            for size, patch in zip(self.latent_shape, self.patch_size)
        )  # type: ignore[assignment]
        tokens_t, tokens_h, tokens_w = self.grid_shape
        if not config.pad_to_patch_multiple:
            # 不允许 pad 时，latent 各维必须被 patch 整除
            for size, patch in zip(self.latent_shape, self.patch_size):
                if size % patch != 0:
                    raise ValueError(
                        "latent shape must be divisible by patch size when "
                        f"pad_to_patch_multiple=False: {self.latent_shape} vs "
                        f"{self.patch_size}"
                    )
        self.num_tokens: int = tokens_t * tokens_h * tokens_w

        # patchify：patch_dim -> dim（线性投影）
        self.patch_embed = nn.Linear(self.patch_dim, self.dim)

        # factorized learned 位置编码：时间 [1, T', 1, 1, dim] + 空间 [1, 1, H', W', dim]
        self.pos_temporal = nn.Parameter(
            torch.randn(1, tokens_t, 1, 1, self.dim) * 0.02
        )
        self.pos_spatial = nn.Parameter(
            torch.randn(1, 1, tokens_h, tokens_w, self.dim) * 0.02
        )

        # 时间步 embedding：正弦编码 [B, dim] -> MLP -> cond [B, dim]
        self.time_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

        # 文本投影：CLIP hidden [B, L, text_dim] -> [B, L, dim]（cross-attn 的 K/V）
        self.text_proj = nn.Linear(config.text_dim, self.dim)

        # DiT blocks（adaLN-Zero：self-attn → cross-attn → FFN）
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    d_model=self.dim,
                    n_head=config.num_heads,
                    drop_out=config.dropout,
                    mlp_ratio=config.mlp_ratio,
                )
                for _ in range(config.num_layers)
            ]
        )

        # 输出头：无仿射 LayerNorm + adaLN（2 路 shift/scale）+ Linear -> patch_dim
        self.final_norm = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.final_modulation = AdaLNModulation(
            self.dim, n_mod=2, zero_init=True
        )
        self.head = nn.Linear(self.dim, self.patch_dim)

    @staticmethod
    def _padded_size(size: int, patch: int) -> int:
        """把 size 向上取整到 patch 的倍数。"""
        return ((size + patch - 1) // patch) * patch

    def _pad_input(self, x: torch.Tensor) -> torch.Tensor:
        """把 latent 的 T/H/W 右侧（下侧）pad 到 patch 的倍数。"""
        _, _, frames, height, width = x.shape
        pt, ph, pw = self.patch_size
        pad_t: int = self._padded_size(frames, pt) - frames
        pad_h: int = self._padded_size(height, ph) - height
        pad_w: int = self._padded_size(width, pw) - width
        if pad_t or pad_h or pad_w:
            if not self.config.pad_to_patch_multiple:
                raise ValueError(
                    "latent shape is not divisible by patch size and "
                    "pad_to_patch_multiple=False: "
                    f"latent={self.latent_shape}, patch={self.patch_size}"
                )
            # F.pad 5D 的顺序：(W_left, W_right, H_top, H_bottom, T_front, T_back)
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t))
        return x

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, T, H, W]（已 pad）-> [B, N, C*pt*ph*pw]。"""
        batch, channels, frames, height, width = x.shape
        pt, ph, pw = self.patch_size
        tp, hp, wp = frames // pt, height // ph, width // pw
        # [B, C, T', pt, H', ph, W', pw] -> [B, T', H', W', C, pt, ph, pw]
        x = x.view(batch, channels, tp, pt, hp, ph, wp, pw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
        return x.view(batch, tp * hp * wp, self.patch_dim)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, C*pt*ph*pw] -> [B, C, T, H, W]（已 pad 尺寸）。"""
        batch = x.shape[0]
        channels: int = self.in_channels
        pt, ph, pw = self.patch_size
        tp, hp, wp = self.grid_shape
        # [B, T', H', W', C, pt, ph, pw] -> [B, C, T', pt, H', ph, W', pw]
        x = x.view(batch, tp, hp, wp, channels, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(batch, channels, tp * pt, hp * ph, wp * pw)

    def _check_input(self, x: torch.Tensor) -> None:
        """校验 latent shape 与 text_embeds / t 的 batch 维一致。"""
        expected: tuple[int, int, int, int] = (self.in_channels, *self.latent_shape)
        if x.ndim != 5 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"x must be [B, {self.in_channels}, {self.latent_shape[0]}, "
                f"{self.latent_shape[1]}, {self.latent_shape[2]}], "
                f"got {tuple(x.shape)}"
            )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """预测 velocity，shape 与输入 x 相同。"""
        self._check_input(x)
        batch: int = x.shape[0]
        if t.ndim != 1 or t.shape[0] != batch:
            raise ValueError(
                f"t must be [B] with B={batch}, got {tuple(t.shape)}"
            )
        if text_embeds.ndim != 3 or text_embeds.shape[0] != batch:
            raise ValueError(
                f"text_embeds must be [B, L, text_dim] with B={batch}, "
                f"got {tuple(text_embeds.shape)}"
            )
        if text_embeds.shape[-1] != self.config.text_dim:
            raise ValueError(
                f"text_embeds last dim ({text_embeds.shape[-1]}) must equal "
                f"text_dim ({self.config.text_dim})"
            )

        # 1) patchify + patch 投影 + factorized 位置编码
        padded: torch.Tensor = self._pad_input(x)
        tokens: torch.Tensor = self._patchify(padded)  # [B, N, patch_dim]
        hidden: torch.Tensor = self.patch_embed(tokens)  # [B, N, dim]
        tp, hp, wp = self.grid_shape
        pos: torch.Tensor = (self.pos_temporal + self.pos_spatial).view(
            1, tp * hp * wp, self.dim
        )
        hidden = hidden + pos.to(dtype=hidden.dtype)

        # 2) 文本条件投影（cross-attn 的 K/V）
        context: torch.Tensor = self.text_proj(text_embeds)  # [B, L, dim]

        # 3) 时间步条件：正弦编码 -> MLP -> cond [B, dim]
        time_embed: torch.Tensor = sinusoidal_timestep_embedding(t, self.dim)
        cond: torch.Tensor = self.time_mlp(time_embed.to(dtype=hidden.dtype))

        # 4) DiT blocks
        for block in self.blocks:
            hidden = block(hidden, cond, context, attn_mask=text_mask)

        # 5) 输出头：final adaLN -> Linear -> unpatchify -> 裁掉 pad
        shift, scale = self.final_modulation(cond, dtype=hidden.dtype)
        hidden = modulate(self.final_norm(hidden), shift, scale)
        out_tokens: torch.Tensor = self.head(hidden)  # [B, N, patch_dim]
        out: torch.Tensor = self._unpatchify(out_tokens)  # [B, C, T, Hpad, Wpad]
        _, _, frames, height, width = x.shape
        out = out[:, :, :frames, :height, :width]
        return out
