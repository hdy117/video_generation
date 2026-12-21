import torch
import torch.nn as nn
import torch.nn.functional as F

from vg.models.attention_base import AttentionBase


class CrossAttentionFast(AttentionBase):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            is_causal=False,
            max_kv_cache=max_kv_cache,
            drop_out=drop_out,
            ffn_factor=ffn_factor,
        )
        self.kv_norm = nn.LayerNorm(d_model)

    def qkv_proj_(
        self, x: torch.Tensor, x_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross-attention 的 Query, key, value projection。"""
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        x_kv_shape: torch.Size = x_kv.shape
        lead_dims_kv: tuple[int, ...] = tuple(x_kv_shape[:-2])
        n_tokens_kv: int = x_kv_shape[-2]

        # x norm
        x_norm: torch.Tensor = self.x_norm(x)
        x_kv_norm: torch.Tensor = self.kv_norm(x_kv)

        # q, k, v projection
        q: torch.Tensor = self.q_proj_func(x_norm)
        k: torch.Tensor = self.k_proj_func(x_kv_norm)
        v: torch.Tensor = self.v_proj_func(x_kv_norm)

        # q: [..., n_head, n_tokens, d_h_model]
        # k/v: [..., n_kv_head, n_tokens_kv, d_h_model]（k/v 的 token 维来自 x_kv）
        q = q.view(*lead_dims, n_tokens, self.n_head, self.d_h_model).transpose(-3, -2)
        k = k.view(
            *lead_dims_kv, n_tokens_kv, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)
        v = v.view(
            *lead_dims_kv, n_tokens_kv, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)

        return q, k, v

    def _attn_block_(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        dropout_prob: float,
    ) -> torch.Tensor:
        """Cross-attention + FFN block。"""
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        # scaled dot production -> [..., n_head, n_tokens, d_h_model]
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_prob,
            is_causal=is_causal,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        # 合并 head 维度 -> [..., n_tokens, d_model]
        attn_output = attn_output.transpose(-3, -2).reshape(
            *lead_dims,
            n_tokens,
            self.d_model,
        )
        attn_output = x + self.atten_out_proj(attn_output)

        # attn_output norm
        attn_output_norm: torch.Tensor = self.attn_out_norm(attn_output)

        # ffn
        out: torch.Tensor = attn_output + self.ffn(attn_output_norm)

        return out

    def forward(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention + FFN block。

        x:    [..., n_tokens, d_model]    (query)
        x_kv: [..., n_tokens_kv, d_model] (key/value)
        attn_mask: 可选，[B, n_tokens_kv] 或 [B, 1, 1, n_tokens_kv] 的 bool mask
                   （True = 参与注意力，False = 屏蔽），或同形状的 additive float mask。
                   用于屏蔽文本 embedding 的 padding token；None 表示不屏蔽。
        -> [..., n_tokens, d_model]
        """
        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(x_kv)
        if attn_mask is not None:
            attn_mask = self._prepare_attn_mask(attn_mask, x, x_kv.shape[-2])

        # qkv
        q, k, v = self.qkv_proj_(x, x_kv)

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k,
            v,
            attn_mask,
            is_causal=self.is_causal,
            dropout_prob=self.dropout_prob if self.training else 0.0,
        )

        return out

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        x_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention + FFN block（推理，无梯度）。

        x:    [..., n_tokens, d_model]    (query)
        x_kv: [..., n_tokens_kv, d_model] (key/value)
        attn_mask: 可选，同 forward。
        -> [..., n_tokens, d_model]
        """
        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(x_kv)
        if attn_mask is not None:
            attn_mask = self._prepare_attn_mask(attn_mask, x, x_kv.shape[-2])

        q, k, v = self.qkv_proj_(x, x_kv)

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k,
            v,
            attn_mask,
            is_causal=False,
            dropout_prob=0.0,
        )

        return out

    @staticmethod
    def _prepare_attn_mask(
        attn_mask: torch.Tensor,
        x: torch.Tensor,
        n_tokens_kv: int,
    ) -> torch.Tensor:
        """校验并规范化 attn_mask，使其可传给 SDPA。

        支持输入形状: [B, n_tokens_kv] / [B, Lq, n_tokens_kv] / [B, 1, 1, n_tokens_kv]；
        输出统一为 4D；bool: True=保留，float: additive。
        int 类型（如 text_mask.npy 的 uint8：1=有效，0=padding）会转成 bool。
        mask 会被迁到与 x 相同的 device。
        """
        if attn_mask.shape[-1] != n_tokens_kv:
            raise ValueError(
                f"attn_mask last dim ({attn_mask.shape[-1]}) must equal "
                f"n_tokens_kv ({n_tokens_kv})"
            )
        mask: torch.Tensor = attn_mask
        # text_mask.npy 是 uint8，SDPA 只接受 bool / float；1 -> True，0 -> False
        if not mask.dtype.is_floating_point and mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        elif mask.ndim == 3:
            mask = mask[:, None, :, :]
        elif mask.ndim != 4:
            raise ValueError(
                f"attn_mask must be 2D/3D/4D, got shape {tuple(mask.shape)}"
            )
        batch: int = x.shape[0]
        if mask.shape[0] not in (1, batch):
            raise ValueError(
                f"attn_mask batch ({mask.shape[0]}) must be 1 or " f"x batch ({batch})"
            )
        # mask 可能来自 numpy/CPU（如缓存的 text_mask.npy），与模型 device 对齐
        if mask.device != x.device:
            mask = mask.to(device=x.device)
        return mask
