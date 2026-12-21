import torch
import math
import torch.nn as nn
import torch.nn.functional as F


class AttentionBase(nn.Module):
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
        super().__init__()

        # pre check ffn factor
        if ffn_factor <= 0:
            raise ValueError(
                f"ffn_factor must be greater than 0. ffn_factor={ffn_factor}"
            )

        # pre check ffn factor dtype
        if not isinstance(ffn_factor, int):
            raise ValueError(f"ffn_factor must be an integer. ffn_factor={ffn_factor}")

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.is_causal: bool = is_causal
        self.max_kv_cache: int = max_kv_cache
        self.dropout_prob: float = drop_out
        self.ffn_dim: int = ffn_factor * self.d_model

        # check d_model
        if self.d_model <= 0:
            raise ValueError(f"d_model must be greater than 0. d_model={self.d_model}")

        # check max_kv_cache
        if self.max_kv_cache < 0:
            raise ValueError(
                f"max_kv_cache must be greater than 0. max_kv_cache={self.max_kv_cache}"
            )

        # check drop_out：显式校验 [0, 1)，错误信息带参数名（否则由 nn.Dropout 抛出且无字段名）
        # 不允许 1.0：会把注意力/FFN 输出全部置零，没有意义
        if not (0.0 <= self.dropout_prob < 1.0):
            raise ValueError(
                f"drop_out must be in [0, 1). drop_out={self.dropout_prob}"
            )

        # check n_head
        if self.n_head <= 0:
            raise ValueError(f"n_head must be greater than 0. n_head={self.n_head}")

        # check n_kv_head
        if self.n_kv_head <= 0:
            self.n_kv_head = self.n_head

        # check n_kv head
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head must be divisible by n_kv_head. n_head={self.n_head}, n_kv_head={self.n_kv_head}"
            )

        # check n_head
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model must be divisible by n_head. d_model={self.d_model}, n_head={self.n_head}"
            )

        # 每个注意力头的维度
        self.d_h_model: int = self.d_model // self.n_head
        # SDPA 的 scale 是乘数，标准值是 1 / sqrt(head_dim)
        self.scale_value: float = math.sqrt(1.0 / self.d_h_model)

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

    def pre_check_input_(self, x: torch.Tensor) -> None:
        """校验输入：至少 3 维，且最后一维等于 d_model。"""
        # rank check
        if x.ndim < 3:
            raise ValueError(
                f"input tensor must be at least 3-dimensional. input tensor shape={x.shape}"
            )

        # pre check
        d_model: int = x.shape[-1]
        if d_model != self.d_model:
            raise ValueError(
                f"ending dimension must be equal to d_model. d_model={self.d_model}, ending dimension={d_model}"
            )

    def q_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_proj(x)

    def k_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.k_proj(x)

    def v_proj_func(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("forward method must be implemented in subclass")
