"""DiT transformer block：adaLN-Zero 调制的 self-attn + cross-attn + FFN。

adaLN 相关实现全部在 vg/models/adaln.py；本文件只做组合，不改 attention 模块。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vg.models.adaln import (
    AdaLNCrossAttention,
    AdaLNFFN,
    AdaLNModulation,
    AdaLNSelfAttention,
)

# 每个 block 的调制向量个数：3 个子层（self-attn / cross-attn / FFN）
# × 3 个参数（shift / scale / gate）= 9
N_MODULATION: int = 9


class DiTBlock(nn.Module):
    """DiT block：adaLN-Zero 条件调制。

    x:         [B, N, d_model]      视频 latent tokens
    cond:      [B, d_model]         时间步 embedding（由 DiT 的正弦编码 + MLP 得到）
    context:   [B, Lkv, d_model]    投影后的文本 tokens（cross-attention 的 K/V）
    attn_mask: None 或 [B, Lkv] 的 bool/uint8 mask（屏蔽文本 padding）
    ->         [B, N, d_model]

    数据流（每层）：

        x ─► self_attn(shift1, scale1, gate1)          残差 x = x + gate1 * attn
          ─► cross_attn(context, shift2, scale2, gate2) 残差 x = x + gate2 * attn
          ─► FFN(shift3, scale3, gate3)                 残差 x = x + gate3 * ffn

    adaLN-Zero 初始化：AdaLNModulation 最后一层零初始化，训练开始时 9 个向量全为 0，
    shift/scale=0（退化为普通 LayerNorm）、gate=0（每个残差支路为 0），整个 block
    是恒等映射，深层堆叠时梯度稳定（参考 DiT 论文）。
    """

    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 6,
        n_kv_head: int | None = None,
        drop_out: float = 0.0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()

        # 参数校验：维度/头数/FFN 宽度必须合法
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_head <= 0:
            raise ValueError(f"n_head must be positive, got {n_head}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
        # n_kv_head 缺省等于 n_head（无 GQA）；<=0 由 AttentionBase 回退到 n_head
        n_kv_head = n_head if n_kv_head is None else n_kv_head
        ffn_dim: int = int(round(d_model * mlp_ratio))
        if ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {ffn_dim}")

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.ffn_dim: int = ffn_dim

        # 三个子层都带 adaLN 调制（各自 3 路 shift/scale/gate）：
        # 扩散模型是双向注意力：is_causal=False；训练不需要 KV cache
        self.self_attn = AdaLNSelfAttention(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            drop_out=drop_out,
            is_causal=False,
        )
        self.cross_attn = AdaLNCrossAttention(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            drop_out=drop_out,
        )
        self.ffn = AdaLNFFN(d_model=d_model, mlp_ratio=mlp_ratio)

        # 条件调制 MLP：cond [B, d_model] -> 9 个 [B, 1, d_model]
        # 零初始化（adaLN-Zero）：训练开始时 shift/scale/gate 全为 0
        self.adaLN_modulation = AdaLNModulation(
            d_model=d_model, n_mod=N_MODULATION, zero_init=True
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        context: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """执行一个 DiT block。

        x:         [B, N, d_model]
        cond:      [B, d_model]
        context:   [B, Lkv, d_model]
        attn_mask: None 或可广播到 [B, 1, 1, Lkv] 的文本 padding mask
        ->         [B, N, d_model]
        """
        # 输入 shape 校验：x 必须是 [B, N, d_model]
        if x.ndim != 3:
            raise ValueError(f"x must be [B, N, d_model], got {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"x last dim ({x.shape[-1]}) must equal d_model ({self.d_model})"
            )
        if cond.shape != (x.shape[0], self.d_model):
            raise ValueError(
                f"cond must be [B, d_model] = {(x.shape[0], self.d_model)}, "
                f"got {tuple(cond.shape)}"
            )

        # 9 路调制：[B, 1, d_model]，dtype 与 x 对齐
        (
            shift1, scale1, gate1,
            shift2, scale2, gate2,
            shift3, scale3, gate3,
        ) = self.adaLN_modulation(cond, dtype=x.dtype)

        # 1) self-attention：x_norm 后做 adaLN 调制，残差乘 gate1
        x = self.self_attn(x, shift=shift1, scale=scale1, gate=gate1)

        # 2) cross-attention：Q 来自视频 tokens，K/V 来自文本 context
        x = self.cross_attn(
            x,
            context,
            attn_mask=attn_mask,
            shift=shift2,
            scale=scale2,
            gate=gate2,
        )

        # 3) FFN：LayerNorm 后做 adaLN 调制，残差乘 gate3
        x = self.ffn(x, shift=shift3, scale=scale3, gate=gate3)

        return x
