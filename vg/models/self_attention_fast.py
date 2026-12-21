import torch
import torch.nn.functional as F

from vg.models.attention_base import AttentionBase


class SelfAttentionFast(AttentionBase):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        is_causal: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            is_causal=is_causal,
            max_kv_cache=max_kv_cache,
            drop_out=drop_out,
            ffn_factor=ffn_factor,
        )

    def qkv_proj_(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query, key, value projection."""
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        # x norm
        x_norm: torch.Tensor = self.x_norm(x)

        # q, k, v projection -> [..., n_tokens, d_model] / [..., n_tokens, n_kv_head * d_h_model]
        q: torch.Tensor = self.q_proj_func(x_norm)
        k: torch.Tensor = self.k_proj_func(x_norm)
        v: torch.Tensor = self.v_proj_func(x_norm)

        # [..., n_head, n_tokens, d_h_model] / [..., n_kv_head, n_tokens, d_h_model]
        q = q.view(*lead_dims, n_tokens, self.n_head, self.d_h_model).transpose(-3, -2)
        k = k.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )
        v = v.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )

        return q, k, v

    def _attn_block_(self, x, q, k, v, is_causal, dropout_prob):
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        # scaled dot production -> [..., n_head, n_tokens, d_h_model]
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention + FFN block。

        x: [..., n_tokens, d_model] -> [..., n_tokens, d_model]
        """
        # pre check
        self.pre_check_input_(x)

        # qkv
        q, k, v = self.qkv_proj_(x)

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k,
            v,
            is_causal=self.is_causal,
            dropout_prob=self.dropout_prob if self.training else 0.0,
        )

        return out

    @torch.no_grad()
    def inference(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention + FFN block。

        x: [..., n_tokens, d_model] -> [..., n_tokens, d_model]
        """
        # pre check
        self.pre_check_input_(x)

        q, k, v = self.qkv_proj_(x)

        # add kv cache here, to do @dongyuan.hu

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k,
            v,
            is_causal=False,
            dropout_prob=0.0,
        )

        return out
