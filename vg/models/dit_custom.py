import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as checkpoint_fn

from vg.models.dit_block_custom import DiTBlockCustom, RotaryPositionEmbedding3D


def sinusoidal_timestep_embedding(
    t: torch.Tensor, dim: int, *, max_period: float = 10000.0
) -> torch.Tensor:
    """正弦位置编码：把时间步 t [B]（float ∈ [0, 1] 或任意实数）编码成 [B, dim]。

    dim 必须为偶数；前 dim/2 维是 sin，后 dim/2 维是 cos，频率按
    max_period^(-2i/dim) 指数递减（Transformer 位置编码的经典形式）。
    """
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be a positive even number, got {dim}")
    half: int = dim // 2
    freqs: torch.Tensor = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    args: torch.Tensor = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiTCustom(nn.Module):
    """DiT：patchify → DiTBlockCustom × n_layer（2 分支 SDPA + 共享 FFN）→ unpatchify。

    x:         [B, in_channels, T, H, W]  latent（Wan2.1 VAE 输出）
    T:         [B] long/int              离散时间步索引（0..T_total-1）
    text:      [B, L, 512]               CLIP 文本 embedding
    text_mask: [B, L]                    1/True = 有效 token，0/False = padding
    ->         [B, in_channels, T, H, W] 预测的 velocity（与输入同 shape）

    patchify：Conv3d(kernel=stride=patch_size, padding=[0,pad_h,0])：
    - 默认 patch_size=1×2×2：H=15 上下各 pad 1，token 网格 13 × 8 × 10 = 1,040，patch dim 64
    - patch_size=1×1×1：无空间下采样（patch_dim 16），token 网格 13 × 15 × 20 = 3,900
    t_embedding（step t 的 sinusoidal 位置编码 + Linear 投影）作为额外 leading token
    用 torch.cat 拼到 x_seq 前面（不走 cross-attn），blocks 之后丢弃该 token；
    self 分支 q/k 应用 3D RoPE（t token 用零角度即恒等旋转）。
    """

    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 8,
        n_kv_head: int | None = None,
        n_layer: int = 7,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
        T_total: int = 25,
        grad_checkpoint: bool = True,
        in_channels: int = 16,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        latent_shape: tuple[int, int, int] = (13, 15, 20),
    ):
        super().__init__()
        if n_head <= 0 or n_layer <= 0 or d_model <= 0 or in_channels <= 0:
            raise ValueError("n_head / n_layer / d_model / in_channels must be positive")
        if T_total <= 0:
            raise ValueError(f"T_total must be positive, got {T_total}")
        n_kv_head = n_head if n_kv_head is None else n_kv_head
        if n_kv_head <= 0:
            raise ValueError("n_kv_head must be greater than 0")
        if len(patch_size) != 3 or any(int(p) <= 0 for p in patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {patch_size}")
        if len(latent_shape) != 3 or any(int(s) <= 0 for s in latent_shape):
            raise ValueError(f"latent_shape must be 3 positive ints, got {latent_shape}")

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.n_layer: int = n_layer
        self.T_total: int = T_total
        self.grad_checkpoint: bool = grad_checkpoint

        # patchify / unpatchify 的几何参数（与 Conv3d 的 kernel / stride / padding 对应）
        self.in_channels: int = int(in_channels)
        self.patch_size: tuple[int, int, int] = tuple(int(p) for p in patch_size)  # type: ignore[assignment]
        self.latent_shape: tuple[int, int, int] = tuple(int(s) for s in latent_shape)  # type: ignore[assignment]
        latent_t, latent_h, latent_w = self.latent_shape
        patch_t, patch_h, patch_w = self.patch_size
        if latent_t % patch_t != 0:
            raise ValueError(
                f"latent_frames ({latent_t}) must be divisible by patch_size_t ({patch_t})"
            )
        if latent_w % patch_w != 0:
            raise ValueError(
                f"latent_width ({latent_w}) must be divisible by patch_size_w ({patch_w})"
            )

        # Conv3d H 方向对称 padding：找最小 pad_h 使输出 patch 行覆盖 pad_h + H 行
        # （patch_h=2, H=15 -> pad_h=1, grid_h=8；patch_h=1 -> pad_h=0, grid_h=15）
        pad_h: int = 0
        while True:
            grid_h: int = (latent_h + 2 * pad_h - patch_h) // patch_h + 1
            if grid_h * patch_h >= pad_h + latent_h:
                break
            pad_h += 1
            if pad_h > patch_h:
                raise ValueError(
                    f"cannot pad latent_height={latent_h} for patch_h={patch_h}"
                )
        self.pad_h: int = pad_h
        self.patch_dim: int = self.in_channels * patch_t * patch_h * patch_w
        self.grid_shape: tuple[int, int, int] = (
            latent_t // patch_t,
            grid_h,
            latent_w // patch_w,
        )
        self.num_tokens: int = (
            self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
        )

        # dit blocks：每个 block 内 2 次 SDPA（self / text）+ 共享 1 个 FFN
        self.attn_blocks = nn.ModuleList(
            DiTBlockCustom(
                d_model=d_model,
                n_head=n_head,
                n_kv_head=n_kv_head,
                drop_out=drop_out,
                ffn_factor=ffn_factor,
            )
            for _ in range(self.n_layer)
        )

        # 3D RoPE（self 分支的 q / k）：prefix_tokens=1 表示开头拼接的 t token 不旋转
        self.rope = RotaryPositionEmbedding3D(
            grid_shape=self.grid_shape,
            d_head=self.d_model // self.n_head,
            prefix_tokens=1,
        )

        # conv3d proj
        self.patchify_fn = nn.Sequential(
            nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.d_model,
                kernel_size=list(self.patch_size),
                stride=list(self.patch_size),
                padding=[0, self.pad_h, 0],
            ),
            nn.GELU(),
        )

        # step t 的正弦位置编码：离散索引 T -> ratio t/T_total -> sin/cos [B, d_model]
        # 再用线性层投影（sinusoidal 固定频率，不参与训练；Linear 可训练）
        self.step_embedding_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )

        # text embedding（CLIP ViT-B/32 hidden dim = 512）
        self.text_embedding_fn = nn.Linear(in_features=512, out_features=self.d_model)

        # 输出头：final norm + Linear(d_model -> patch_dim)
        self.final_norm = nn.LayerNorm(normalized_shape=self.d_model)
        self.head = nn.Linear(in_features=self.d_model, out_features=self.patch_dim)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, N, patch_dim] -> [B, C, T, H_pad, W_pad]（含 H 的 pad 行）。"""
        batch: int = tokens.shape[0]
        pt, ph, pw = self.patch_size
        gt, gh, gw = self.grid_shape
        # [B, T', H', W', C, pt, ph, pw] -> [B, C, T', pt, H', ph, W', pw]
        x: torch.Tensor = tokens.view(batch, gt, gh, gw, self.in_channels, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(batch, self.in_channels, gt * pt, gh * ph, gw * pw)

    def forward(
        self,
        x: torch.Tensor,
        T: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"x dim must be [batch, channel, t, h, w], but got {x.shape}"
            )
        batch, frames, height, width = x.shape[0], x.shape[2], x.shape[3], x.shape[4]

        # T：只接受 [B] 的 long/int 离散时间步索引
        if T.ndim != 1 or T.shape[0] != batch:
            raise ValueError(f"T must be [B] with B={batch}, got {tuple(T.shape)}")
        if T.dtype not in (torch.int, torch.long):
            raise ValueError(f"T must be int/long tensor, got {T.dtype}")
        if T.device != x.device:
            T = T.to(device=x.device)
        if int(T.min()) < 0 or int(T.max()) >= self.T_total:
            raise ValueError(
                f"T index must be in [0, {self.T_total}), got "
                f"min={int(T.min())}, max={int(T.max())}"
            )

        if text.ndim != 3 or text.shape[0] != batch or text.shape[-1] != 512:
            raise ValueError(
                f"text must be [B, L, 512] with B={batch}, got {tuple(text.shape)}"
            )

        # conv3d proj, [batch, d_model, t', h', w']
        x_patch: torch.Tensor = self.patchify_fn(x)
        n_tokens: int = x_patch.shape[-3] * x_patch.shape[-2] * x_patch.shape[-1]
        if n_tokens != self.num_tokens:
            raise ValueError(
                f"patchify produced {n_tokens} tokens, expected {self.num_tokens} "
                f"(grid {self.grid_shape}); x shape={tuple(x.shape)}"
            )

        # input x sequence, [batch, n_token, d_model]
        x_seq: torch.Tensor = x_patch.view(batch, self.d_model, n_tokens).transpose(
            -2, -1
        )

        # t_embedding 作为额外 token 拼到 x_seq 前面（不再走 cross-attn）：
        # T 是离散索引，先转 ratio ∈ [0, 1)，再做 sinusoidal 位置编码 + 线性投影
        t_ratio: torch.Tensor = T.float() / float(self.T_total)
        t_sin: torch.Tensor = sinusoidal_timestep_embedding(t_ratio, self.d_model)
        t_embedding: torch.Tensor = self.step_embedding_proj(t_sin).unsqueeze(1)
        x_seq = torch.cat([t_embedding.to(dtype=x_seq.dtype), x_seq], dim=-2)

        # text embedding, text:[batch, L, 512] -> [batch, L, d_model]
        text_embedding: torch.Tensor = self.text_embedding_fn(text)

        # 可选可变长度 latent mask：[B, T_latent] bool（True=有效帧），
        # 展成 token mask [B, 1, 1, n_tokens + 1] 传给各 block 的 self-attention
        self_mask: torch.Tensor | None = None
        if latent_mask is not None:
            expected: tuple[int, int] = (batch, self.grid_shape[0])
            if tuple(latent_mask.shape) != expected:
                raise ValueError(
                    f"latent_mask must be [B, T_latent]={expected}, "
                    f"got {tuple(latent_mask.shape)}"
                )
            frame_mask: torch.Tensor = (
                latent_mask if latent_mask.dtype == torch.bool else latent_mask.bool()
            )
            if frame_mask.device != x_seq.device:
                frame_mask = frame_mask.to(device=x_seq.device)
            hw_tokens: int = self.grid_shape[1] * self.grid_shape[2]
            token_mask: torch.Tensor = (
                frame_mask.unsqueeze(-1)
                .expand(batch, self.grid_shape[0], hw_tokens)
                .reshape(batch, self.num_tokens)
            )
            # 开头拼接的 t token 始终有效
            t_valid: torch.Tensor = torch.ones(
                batch, 1, dtype=torch.bool, device=token_mask.device
            )
            token_mask = torch.cat([t_valid, token_mask], dim=1)
            self_mask = token_mask[:, None, None, :]

        # dit（逐 block activation checkpointing：省显存、反向时重算前向）
        use_checkpoint: bool = (
            self.grad_checkpoint and self.training and torch.is_grad_enabled()
        )
        for attn_blk in self.attn_blocks:
            if use_checkpoint:

                def _run_block(
                    x_in: torch.Tensor,
                    text_in: torch.Tensor,
                    _blk: DiTBlockCustom = attn_blk,
                ) -> torch.Tensor:
                    return _blk.forward(
                        x_in,
                        text_in,
                        text_mask=text_mask,
                        rope=self.rope,
                        self_mask=self_mask,
                    )

                x_seq = checkpoint_fn(
                    _run_block, x_seq, text_embedding, use_reentrant=False
                )
            else:
                x_seq = attn_blk.forward(
                    x_seq,
                    text_embedding,
                    text_mask=text_mask,
                    rope=self.rope,
                    self_mask=self_mask,
                )

        # 丢掉开头拼接的 t token，恢复 num_tokens
        x_seq = x_seq[:, 1:, :]

        # 输出头：final norm -> Linear -> unpatchify -> 裁掉 H 的 pad 行
        x_seq = self.final_norm(x_seq)
        x_tokens: torch.Tensor = self.head(x_seq)  # [batch, n_tokens, patch_dim]
        out: torch.Tensor = self._unpatchify(x_tokens)  # [B, C, T, H_pad, W_pad]
        return out[:, :, :frames, self.pad_h : self.pad_h + height, :width]
