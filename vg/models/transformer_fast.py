from sympy import ff
import torch, math
import torch.nn as nn
import torch.nn.functional as F
from utils import get_logger

logger = get_logger()


class AttentionBase(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        is_casual: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__()

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.is_casual: bool = is_casual
        self.max_kv_cache: int = max_kv_cache
        self.dropout_prob: float = drop_out if self.training else 0.0
        self.ffn_dim: int = ffn_factor * self.d_model

        # check d_model
        if self.d_model <= 0:
            logger.error(f"d_model must be greater than 0. d_model={self.d_model}")
            raise ValueError(f"d_model must be greater than 0. d_model={self.d_model}")

        # check max_kv_cache
        if self.max_kv_cache < 0:
            logger.error(
                f"max_kv_cache must be greater than 0. max_kv_cache={self.max_kv_cache}"
            )
            raise ValueError(
                f"max_kv_cache must be greater than 0. max_kv_cache={self.max_kv_cache}"
            )

        # check n_kv_head
        if self.n_kv_head <= 0:
            self.n_kv_head = self.n_head

        # check n_head
        if self.d_model % self.n_head != 0:
            logger.error(
                f"d_model must be divisible by n_head. d_model={self.d_model}, n_head={self.n_head}"
            )
            raise ValueError(
                f"d_model must be divisible by n_head. d_model={self.d_model}, n_head={self.n_head}"
            )

        self.d_h_model = self.d_model // self.n_head
        self.scale_value: float = math.sqrt(self.d_h_model)

        # q,k,v projection
        self.q_proj = nn.Linear(in_features=self.d_model, out_features=self.d_model)
        self.k_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_h_model * self.n_kv_head
        )
        self.v_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_h_model * self.n_kv_head
        )
        self.atten_out_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )

        # x norm
        self.x_norm = nn.LayerNorm(normalized_shape=self.d_model)
        self.attn_out_norm = nn.LayerNorm(normalized_shape=self.d_model)

        # dropout
        self.dropout_fn = nn.Dropout(p=self.dropout_prob)

        # ffn
        self.ffn = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.ffn_dim),
            nn.GELU(),
            nn.Linear(in_features=self.ffn_dim, out_features=self.d_model),
            self.dropout_fn,
        )

    def pre_check_input_(self, x: torch.Tensor):
        # rank check
        if x.ndim < 3:
            logger.error(
                f"input tensor must be at least 3-dimensional. input tensor shape={x.shape}"
            )
            raise ValueError(
                f"input tensor must be at least 3-dimensional. input tensor shape={x.shape}"
            )

        # pre check
        d_model: int = x.shape[-1]
        if d_model != self.d_model:
            logger.error(
                f"ending dimension must be equal to d_model. d_model={self.d_model}, ending dimension={d_model}"
            )
            raise ValueError(
                f"ending dimension must be equal to d_model. d_model={self.d_model}, ending dimension={d_model}"
            )

    def q_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_proj(x)

    def k_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.k_proj(x)

    def v_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_proj(x)


class SelfAttentionFast(AttentionBase):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        is_casual: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            is_casual=is_casual,
            max_kv_cache=max_kv_cache,
            drop_out=drop_out,
            ffn_factor=ffn_factor,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # dims
        x_shape: torch.Size = x.size()
        lead_dims = x_shape[:-2]
        n_tokens: int = x_shape[-2]

        # q, k, v projection
        q: torch.Tensor = self.q_proj_func(x)
        k: torch.Tensor = self.k_proj_func(x)

        # pre check
        self.pre_check_input_(x)

        # x norm
        x_norm: torch.Tensor = self.x_norm(x)

        # q, k, v projection
        q: torch.Tensor = self.q_proj_func(x_norm)
        k: torch.Tensor = self.k_proj_func(x_norm)
        v: torch.Tensor = self.v_proj_func(x_norm)

        # [..., n_head/n_kv_head, n_tokens, d_h_model]
        q = q.view(*lead_dims, n_tokens, self.n_head, self.d_h_model).transpose(-2, -1)
        k = k.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -2, -1
        )
        v = v.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -2, -1
        )

        # scaled dot production
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.drop_out,
            is_causal=self.is_casual,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        attn_output = x + self.atten_out_proj(attn_output)

        # attn_output norm
        attn_output_norm: torch.Tensor = self.attn_out_norm(attn_output)

        # ffn
        out: torch.Tensor = attn_output + self.ffn(attn_output_norm)

        return out


class CrossAttentionFast(AttentionBase):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        is_casual: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            is_casual=is_casual,
            max_kv_cache=max_kv_cache,
            drop_out=drop_out,
            ffn_factor=ffn_factor,
        )
        self.kv_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        # dims
        x_shape: torch.Size = x.size()
        lead_dims = x_shape[:-2]
        n_tokens: int = x_shape[-2]

        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(x_kv)

        # pre check
        if x_kv.shape()[-2] != n_tokens:
            logger.error(f"Input size mismatch: {x_kv.shape()[-2]} != {n_tokens}")
            raise ValueError(f"Input size mismatch: {x_kv.shape()[-2]} != {n_tokens}")

        # x norm
        x_norm: torch.Tensor = self.x_norm(x)
        x_kv_norm: torch.Tensor = self.kv_norm(x_kv)

        # q, k, v projection
        q: torch.Tensor = self.q_proj_func(x_norm)
        k: torch.Tensor = self.k_proj_func(x_kv_norm)
        v: torch.Tensor = self.v_proj_func(x_kv_norm)

        # [..., n_head/n_kv_head, n_tokens, d_h_model]
        q = q.view(*lead_dims, n_tokens, self.n_head, self.d_h_model).transpose(-2, -1)
        k = k.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -2, -1
        )
        v = v.view(*lead_dims, n_tokens, self.n_kv_head, self.d_h_model).transpose(
            -2, -1
        )

        # scaled dot production
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.drop_out,
            is_causal=self.is_casual,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        attn_output = x + self.atten_out_proj(attn_output)

        # attn_output norm
        attn_output_norm: torch.Tensor = self.attn_out_norm(attn_output)

        # ffn
        out: torch.Tensor = attn_output + self.ffn(attn_output_norm)

        return out
