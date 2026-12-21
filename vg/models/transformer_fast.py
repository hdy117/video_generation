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

    def self_attn_(self, x, q, k, v, is_causal, dropout_prob):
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
        out = self.self_attn_(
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
        out = self.self_attn_(
            x,
            q,
            k,
            v,
            is_causal=False,
            dropout_prob=0.0,
        )

        return out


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

    def cross_attn_(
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
        out = self.cross_attn_(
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
        out = self.cross_attn_(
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
