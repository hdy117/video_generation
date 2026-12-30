import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as checkpoint_fn

from vg.models.dit_block_custom import (
    DiTBlockCustom,
    FinalAdalnZero,
    RotaryPositionEmbedding3D,
)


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
    """DiT：patchify → DiTBlockCustom × n_layer（MMDiT joint attention + adaLN）→ unpatchify。

    x:         [B, in_channels, T, H, W]  latent（Wan2.1 VAE 输出）
    T:         [B] long/int              离散时间步索引（0..T_total-1）
    text:      [B, L, 512]               CLIP 文本 embedding
    text_mask: [B, L]                    1/True = 有效 token，0/False = padding
    ->         [B, in_channels, T, H, W] 预测的 velocity（与输入同 shape）

    patchify：Conv3d(kernel=stride=patch_size, padding=[0,pad_h,0])：
    - 默认 patch_size=1×2×2：H=15 上下各 pad 1，token 网格 13 × 8 × 10 = 1,040，patch dim 64
    - patch_size=1×1×1：无空间下采样（patch_dim 16），token 网格 13 × 15 × 20 = 3,900
    t_embedding（step t 的 sinusoidal 位置编码 + 2 层 MLP 投影，[B, 1, d]）：
    - 离散索引 T ∈ [0, T_total) 先缩放到 [0, 1000)（标准 DiT/SD3 timestep 尺度，
      覆盖全部 sin/cos 频率段），再 sinusoidal 编码 + MLP（Linear→GELU→Linear）；
    - 作为 adaLN 的全局条件 c（[B, 1, d]）调制每个 block 的 x / cond 流。
    cond 流 = text tokens [B, L, d]（joint attention 的第二个流，不含 t token）。
    x 流（latent tokens）的 q/k 应用 3D RoPE；cond 流不旋转。
    输出头前有 final adaLN（无仿射 LN + t_embedding 条件 shift/scale）。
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
            raise ValueError(
                "n_head / n_layer / d_model / in_channels must be positive"
            )
        if d_model % 2 != 0:
            raise ValueError(
                f"d_model must be even (sinusoidal embedding), got {d_model}"
            )
        if d_model % n_head != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_head ({n_head})"
            )
        if T_total <= 0:
            raise ValueError(f"T_total must be positive, got {T_total}")
        n_kv_head = n_head if n_kv_head is None else n_kv_head
        if n_kv_head <= 0:
            raise ValueError("n_kv_head must be greater than 0")
        if len(patch_size) != 3 or any(int(p) <= 0 for p in patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {patch_size}")
        if len(latent_shape) != 3 or any(int(s) <= 0 for s in latent_shape):
            raise ValueError(
                f"latent_shape must be 3 positive ints, got {latent_shape}"
            )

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

        # dit blocks：MMDiT joint attention（x 流 + cond 流）+ 各自 FFN + adaLN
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

        # 3D RoPE（只作用在 x 流 q / k；cond 流（text tokens）不旋转）
        self.rope = RotaryPositionEmbedding3D(
            grid_shape=self.grid_shape,
            d_head=self.d_model // self.n_head,
            prefix_tokens=0,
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

        # step t 的正弦位置编码：离散索引 T 缩放到 [0, 1000)（标准 DiT/SD3 timestep
        # 尺度，保证 sin/cos 各频率通道都有足够分辨率）-> sin/cos [B, d_model]，
        # 再过 2 层 MLP 投影（Linear→GELU→Linear；sinusoidal 固定频率不训练）
        self.timestep_scale: float = 1000.0 / float(self.T_total)
        self.step_embedding_proj = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.d_model),
            nn.GELU(),
            nn.Linear(in_features=self.d_model, out_features=self.d_model),
        )

        # text embedding（CLIP ViT-B/32 hidden dim = 512）
        self.text_embedding_fn = nn.Sequential(
            nn.Linear(in_features=512, out_features=self.d_model),
            nn.GELU(),
            nn.Linear(in_features=self.d_model, out_features=self.d_model),
        )

        # 输出头：final adaLN（无仿射 LN + step_t_cond 条件 shift/scale）-> Linear
        self.final_adaln = FinalAdalnZero(d_model=self.d_model)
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

    def _forward_impl(
        self,
        x: torch.Tensor,
        T: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None,
        latent_mask: torch.Tensor | None,
        *,
        inference: bool,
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

        # t embedding：离散索引 T 缩放到 [0, 1000) -> sinusoidal -> Linear -> [B, 1, d]
        t_scaled: torch.Tensor = T.float() * self.timestep_scale
        t_sin: torch.Tensor = sinusoidal_timestep_embedding(t_scaled, self.d_model)
        t_embedding: torch.Tensor = self.step_embedding_proj(t_sin).unsqueeze(1)

        # cond 流 = text tokens，[B, L, d]（t 只通过 adaLN 的 c 注入）
        text_embedding: torch.Tensor = self.text_embedding_fn(text)
        cond: torch.Tensor = text_embedding.to(dtype=x_seq.dtype)
        cond_mask: torch.Tensor | None = None
        if text_mask is not None:
            m: torch.Tensor = text_mask
            # 统一成 bool（True=保留；浮点按非零→True），避免 float 被 SDPA 当
            # additive mask 解释
            if m.dtype != torch.bool:
                m = m != 0
            if m.ndim == 4:
                m = m[:, 0, 0, :]
            if m.ndim != 2 or m.shape[0] != batch or m.shape[1] != text.shape[1]:
                raise ValueError(
                    f"text_mask must be [B, {text.shape[1]}] with B={batch}, "
                    f"got {tuple(text_mask.shape)}"
                )
            if m.device != x_seq.device:
                m = m.to(device=x_seq.device)
            cond_mask = m

        # 可选可变长度 latent mask：[B, T_latent] bool（True=有效帧），
        # 展成 x 流 token mask [B, num_tokens] 传给 joint attention 的 key mask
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
            self_mask = (
                frame_mask.unsqueeze(-1)
                .expand(batch, self.grid_shape[0], hw_tokens)
                .reshape(batch, self.num_tokens)
            )

        # dit（训练时逐 block activation checkpointing：省显存、反向时重算前向）
        use_checkpoint: bool = (
            self.grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and not inference
        )
        for attn_blk in self.attn_blocks:
            if use_checkpoint:

                def _run_block(
                    x_in: torch.Tensor,
                    cond_in: torch.Tensor,
                    _blk: DiTBlockCustom = attn_blk,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return _blk.forward(
                        x_in,
                        cond_in,
                        c=t_embedding,
                        cond_mask=cond_mask,
                        self_mask=self_mask,
                        rope=self.rope,
                    )

                x_seq, cond = checkpoint_fn(
                    _run_block, x_seq, cond, use_reentrant=False
                )
            elif inference:
                x_seq, cond = attn_blk.inference(
                    x_seq,
                    cond,
                    c=t_embedding,
                    cond_mask=cond_mask,
                    self_mask=self_mask,
                    rope=self.rope,
                )
            else:
                x_seq, cond = attn_blk.forward(
                    x_seq,
                    cond,
                    c=t_embedding,
                    cond_mask=cond_mask,
                    self_mask=self_mask,
                    rope=self.rope,
                )

        # 输出头：final adaLN -> Linear -> unpatchify -> 裁掉 H 的 pad 行
        x_seq = self.final_adaln(x_seq, t_embedding)
        x_tokens: torch.Tensor = self.head(x_seq)  # [batch, n_tokens, patch_dim]
        out: torch.Tensor = self._unpatchify(x_tokens)  # [B, C, T, H_pad, W_pad]
        return out[:, :, :frames, self.pad_h : self.pad_h + height, :width]

    def forward(
        self,
        x: torch.Tensor,
        T: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """训练前向：joint attention（x 流 + cond 流）+ adaLN 调制。"""
        return self._forward_impl(x, T, text, text_mask, latent_mask, inference=False)

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        T: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        latent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推理前向：无梯度、无 dropout，其余与 forward 一致（Euler 采样用）。"""
        return self._forward_impl(x, T, text, text_mask, latent_mask, inference=True)
