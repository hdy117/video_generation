"""adaLN / adaLN-Zero 调制，以及带 adaLN 调制的注意力/FFN 子层。

独立于 attention 模块（不修改 attention_base / self_attention_fast /
cross_attention_fast）：用组合方式持有原注意力模块，复用它的投影层、
GQA 配置和 mask 校验，只把归一化/残差替换成 adaLN 的 shift / scale / gate。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vg.models.cross_attention_fast import CrossAttentionFast
from vg.models.self_attention_fast import SelfAttentionFast


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
) -> torch.Tensor:
    """adaLN 调制：``x * (1 + scale) + shift``。

    x: [..., L, d_model]（通常是 LayerNorm 之后的张量）
    shift / scale: None，或可广播到 x 的 [..., 1, d_model]
    -> [..., L, d_model]

    shift 与 scale 必须同时给或同时为 None；``1 + scale`` 中的 1 让
    adaLN-Zero 零初始化时退化为普通 LayerNorm（1 + 0 = 1）。
    """
    if shift is None and scale is None:
        return x
    if shift is None or scale is None:
        raise ValueError("shift and scale must be both provided or both None")
    return x * (1.0 + scale) + shift


class AdaLNModulation(nn.Module):
    """条件向量 -> n_mod 个调制向量（shift / scale / gate）。

    cond: [B, d_model]（如时间步 embedding）
    -> tuple of n_mod 个 [B, 1, d_model]（沿 token 维广播）

    zero_init=True 时最后一层线性层零初始化（adaLN-Zero）：训练开始时所有
    shift/scale/gate 为 0，残差门控为 0，整个 block 为恒等映射。
    """

    def __init__(
        self, d_model: int, n_mod: int = 9, *, zero_init: bool = True
    ) -> None:
        super().__init__()
        # 参数校验：维度与输出路数必须为正
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_mod <= 0:
            raise ValueError(f"n_mod must be positive, got {n_mod}")
        self.d_model: int = d_model
        self.n_mod: int = n_mod
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(in_features=d_model, out_features=n_mod * d_model),
        )
        if zero_init:
            # adaLN-Zero：初始时调制全 0
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self, cond: torch.Tensor, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, ...]:
        """cond [B, d_model] -> n_mod 个 [B, 1, d_model]。

        dtype 不为 None 时把输出转成该 dtype（如与 bf16 激活对齐）。
        """
        if cond.ndim != 2 or cond.shape[-1] != self.d_model:
            raise ValueError(
                f"cond must be [B, {self.d_model}], got {tuple(cond.shape)}"
            )
        # 调制 MLP 权重 dtype 可能与输入不同（bf16 autocast），先对齐到权重 dtype
        weight_dtype: torch.dtype = self.mlp[-1].weight.dtype
        mod: torch.Tensor = self.mlp(cond.to(dtype=weight_dtype))
        mod = mod.view(cond.shape[0], self.n_mod, self.d_model)
        vectors: tuple[torch.Tensor, ...] = tuple(
            vec.unsqueeze(1) for vec in mod.unbind(dim=1)
        )
        if dtype is not None:
            vectors = tuple(vec.to(dtype=dtype) for vec in vectors)
        return vectors


def _merge_heads(
    attn_output: torch.Tensor,
    lead_dims: tuple[int, ...],
    n_tokens: int,
    d_model: int,
) -> torch.Tensor:
    """[..., n_head, n_tokens, d_head] -> [..., n_tokens, d_model]。"""
    return attn_output.transpose(-3, -2).reshape(*lead_dims, n_tokens, d_model)


class AdaLNSelfAttention(nn.Module):
    """带 adaLN 调制的 self-attention 子层（不含 FFN）。

    组合一个 SelfAttentionFast(`self.attn`)：复用 q/k/v/out 投影与 GQA 配置。
    两处改造：
      - 用无仿射 LayerNorm(`self.norm`) + modulate 代替原 x_norm（原 x_norm
        替换为 Identity，避免二次归一化）；
      - 释放原模块自带的 attn_out_norm / ffn（FFN 由 AdaLNFFN 负责）。
    x: [..., N, d_model]
    shift / scale / gate: None 或可广播到 x 的 [..., 1, d_model]
    -> [..., N, d_model]
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        drop_out: float = 0.1,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        self.attn = SelfAttentionFast(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            is_causal=is_causal,
            max_kv_cache=0,
            drop_out=drop_out,
            ffn_factor=4,
        )
        # adaLN 的 gamma/beta 由 shift/scale 提供：原 x_norm 置为 Identity，
        # 归一化改在 forward 里用 self.norm（无仿射）完成，再接 modulate
        self.attn.x_norm = nn.Identity()
        # 释放不再使用的后 norm 与 FFN（FFN 由 AdaLNFFN 负责）
        del self.attn.attn_out_norm
        del self.attn.ffn
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)

    def _forward(
        self,
        x: torch.Tensor,
        shift: torch.Tensor | None,
        scale: torch.Tensor | None,
        gate: torch.Tensor | None,
        dropout_prob: float,
    ) -> torch.Tensor:
        """内部实现：forward 与 inference 共用，仅 dropout 不同。"""
        # dims
        lead_dims: tuple[int, ...] = tuple(x.shape[:-2])
        n_tokens: int = x.shape[-2]

        # 无仿射 LayerNorm -> adaLN 调制
        h: torch.Tensor = modulate(self.norm(x), shift, scale)

        # 复用 SelfAttentionFast.qkv_proj_（其 x_norm 已是 Identity）
        # q: [..., n_head, n_tokens, d_h]；k/v: [..., n_kv_head, n_tokens, d_h]
        q: torch.Tensor
        k: torch.Tensor
        v: torch.Tensor
        q, k, v = self.attn.qkv_proj_(h)

        # SDPA -> [..., n_head, n_tokens, d_h_model]
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout_prob,
            is_causal=self.attn.is_causal,
            scale=self.attn.scale_value,
            enable_gqa=self.attn.n_head != self.attn.n_kv_head,
        )
        # 合并 head -> [..., n_tokens, d_model] -> 输出投影
        merged: torch.Tensor = _merge_heads(
            attn_output, lead_dims, n_tokens, self.attn.d_model
        )
        proj: torch.Tensor = self.attn.atten_out_proj(merged)
        # adaLN-Zero 残差门控
        if gate is not None:
            proj = proj * gate
        return x + proj

    def forward(
        self,
        x: torch.Tensor,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention 子层 + adaLN 调制。"""
        self.attn.pre_check_input_(x)
        dropout_prob: float = (
            self.attn.dropout_prob if self.training else 0.0
        )
        return self._forward(x, shift, scale, gate, dropout_prob)

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推理（无梯度、无 dropout）；DiT 不使用 rolling KV cache。"""
        self.attn.pre_check_input_(x)
        return self._forward(x, shift, scale, gate, 0.0)


class AdaLNCrossAttention(nn.Module):
    """带 adaLN 调制的 cross-attention 子层（不含 FFN）。

    组合一个 CrossAttentionFast(`self.attn`)：复用 q/k/v/out 投影、kv_norm
    与 `_prepare_attn_mask`。只对 query 侧做 adaLN 调制（K/V 侧 kv_norm 不变）。
    x: [..., Lq, d_model], x_kv: [..., Lkv, d_model]
    -> [..., Lq, d_model]
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        drop_out: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = CrossAttentionFast(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            max_kv_cache=0,
            drop_out=drop_out,
            ffn_factor=4,
        )
        # query 侧：原 x_norm 置为 Identity，归一化 + 调制在 forward 中完成
        self.attn.x_norm = nn.Identity()
        # 释放不再使用的后 norm 与 FFN（FFN 由 AdaLNFFN 负责）
        del self.attn.attn_out_norm
        del self.attn.ffn
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)

    def _forward(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: torch.Tensor | None,
        shift: torch.Tensor | None,
        scale: torch.Tensor | None,
        gate: torch.Tensor | None,
        dropout_prob: float,
    ) -> torch.Tensor:
        """内部实现：forward 与 inference 共用，仅 dropout 不同。"""
        # dims
        lead_dims: tuple[int, ...] = tuple(x.shape[:-2])
        n_tokens: int = x.shape[-2]

        # 无仿射 LayerNorm -> adaLN 调制（只作用在 query 侧）
        h: torch.Tensor = modulate(self.norm(x), shift, scale)

        # 复用 CrossAttentionFast.qkv_proj_：
        # h 的 x_norm 是 Identity；x_kv 仍走原来的 kv_norm（不受 adaLN 影响）
        # q: [..., n_head, Lq, d_h]；k/v: [..., n_kv_head, Lkv, d_h]
        q: torch.Tensor
        k: torch.Tensor
        v: torch.Tensor
        q, k, v = self.attn.qkv_proj_(h, x_kv)

        # cross-attention 没有因果概念：SDPA 恒 is_causal=False
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_prob,
            is_causal=False,
            scale=self.attn.scale_value,
            enable_gqa=self.attn.n_head != self.attn.n_kv_head,
        )
        # 合并 head -> [..., Lq, d_model] -> 输出投影
        merged: torch.Tensor = _merge_heads(
            attn_output, lead_dims, n_tokens, self.attn.d_model
        )
        proj: torch.Tensor = self.attn.atten_out_proj(merged)
        # adaLN-Zero 残差门控
        if gate is not None:
            proj = proj * gate
        return x + proj

    def _prepare_mask(
        self, attn_mask: torch.Tensor | None, x: torch.Tensor, n_tokens_kv: int
    ) -> torch.Tensor | None:
        """复用 CrossAttentionFast 的通用 mask 规范化（校验/展开/对齐）。"""
        if attn_mask is None:
            return None
        return CrossAttentionFast._prepare_attn_mask(
            attn_mask,
            x,
            n_tokens_kv,
            n_head=self.attn.n_head,
            n_kv_head=self.attn.n_kv_head,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention 子层 + adaLN 调制。"""
        self.attn.pre_check_input_(x)
        self.attn.pre_check_input_(x_kv)
        mask: torch.Tensor | None = self._prepare_mask(
            attn_mask, x, x_kv.shape[-2]
        )
        dropout_prob: float = (
            self.attn.dropout_prob if self.training else 0.0
        )
        return self._forward(
            x, x_kv, mask, shift, scale, gate, dropout_prob
        )

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推理（无梯度、无 dropout）。"""
        self.attn.pre_check_input_(x)
        self.attn.pre_check_input_(x_kv)
        mask: torch.Tensor | None = self._prepare_mask(
            attn_mask, x, x_kv.shape[-2]
        )
        return self._forward(x, x_kv, mask, shift, scale, gate, 0.0)


class AdaLNFFN(nn.Module):
    """adaLN 调制的 FFN 子层。

    x: [..., N, d_model]
    shift / scale / gate: None 或可广播到 x 的 [..., 1, d_model]
    -> [..., N, d_model]

    数据流：modulate(LayerNorm(x)) → Linear → GELU → Linear，残差乘 gate。
    """

    def __init__(self, d_model: int = 512, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        # 参数校验
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
        ffn_dim: int = int(round(d_model * mlp_ratio))
        if ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {ffn_dim}")
        self.d_model: int = d_model
        self.ffn_dim: int = ffn_dim
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(in_features=d_model, out_features=ffn_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(in_features=ffn_dim, out_features=d_model)

    def forward(
        self,
        x: torch.Tensor,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FFN 子层 + adaLN 调制。"""
        if x.ndim < 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"x must be [..., N, {self.d_model}], got {tuple(x.shape)}"
            )
        h: torch.Tensor = modulate(self.norm(x), shift, scale)
        y: torch.Tensor = self.fc2(self.act(self.fc1(h)))
        # adaLN-Zero 残差门控
        if gate is not None:
            y = y * gate
        return x + y
