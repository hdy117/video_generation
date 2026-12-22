import torch
import torch.nn.functional as F

from vg.models.attention_base import AttentionBase
from vg.models.rolling_cache import RollingKVCache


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
        # 推理用 rolling KV cache；首次 inference 时按输入形状惰性创建
        self.kv_cache: RollingKVCache | None = None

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

    def _attn_block_(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        dropout_prob: float,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        """Self-attention + FFN block（推理）。

        x: [..., n_tokens, d_model] -> [..., n_tokens, d_model]

        max_kv_cache == 0 时不使用 cache（等价于 forward）；
        max_kv_cache > 0 时把 k/v 写入 rolling KV cache（最多保留最近
        max_kv_cache 个 token），支持 prefill（多 token）与逐 token decode。
        """
        # pre check
        self.pre_check_input_(x)

        q, k, v = self.qkv_proj_(x)
        n_tokens: int = k.shape[-2]
        kv_len: int = n_tokens

        if self.max_kv_cache <= 0:
            # 不启用 cache：直接做一次普通注意力
            out: torch.Tensor = self._attn_block_(
                x,
                q,
                k,
                v,
                is_causal=self.is_causal,
                dropout_prob=0.0,
            )
            return out

        # 惰性创建 / 复用 rolling cache；形状或 dtype 变化时重建
        cache: RollingKVCache = self._ensure_cache(k)
        had_history: bool = cache.length > 0
        # append k,v into cache
        cache.append(k, v)
        k, v = cache.get()
        # kv_len is old kv_len + len(current k)
        kv_len = k.shape[-2]

        # ------------------------------------------------------------------
        # 选择 causal 方式：SDPA 的 is_causal=True 是「左上角对齐」的三角 mask，
        # 只在 q_len == kv_len（prefill）时等价于标准 causal；
        # 一旦 kv_len > q_len（decode，cache 里有历史），必须自己控制。
        #
        #   is_causal | 场景              | is_causal 参数 | attn_mask
        #   ----------+-------------------+----------------+-----------------------
        #   False     | 任意              | False          | None（全部可见）
        #   True      | prefill (无历史)  | True           | None（SDPA 三角）
        #   True      | 单 token decode   | False          | None（q 看全部 cache）
        #   True      | 多 token decode   | False          | _decode_causal_mask()
        #
        # 多 token decode 的 mask（例：历史 4 个 token，本次新 chunk 2 个 token，
        # kv_len = 6, n_tokens = 2；行 = q 位置 i，列 = kv 位置）：
        #
        #   kv_pos:  0  1  2  3 | 4  5
        #            └── 历史 ──┘ └ 新 chunk ┘
        #   q0 (i=0): 1  1  1  1 | 1  0    ← 可看 0..(kv_len-n_tokens)+0 = 0..4
        #   q1 (i=1): 1  1  1  1 | 1  1    ← 可看 0..(kv_len-n_tokens)+1 = 0..5
        #
        # 1 = 保留（True），0 = 屏蔽（False）；公式：kv_pos <= (kv_len - n_tokens) + i
        # 缓存回绕后 kv 里是「最近 capacity 个 token」，最后 n_tokens 个仍是本次
        # chunk，所以同一公式依然成立。
        # ------------------------------------------------------------------
        attn_mask: torch.Tensor | None = None
        if not self.is_causal:
            # 非 causal：每个 query 看全部 cache（历史 + 本次 chunk）
            is_causal = False
        elif not had_history:
            # causal prefill：只有本次的 token（q_len == kv_len），直接用 SDPA 的 is_causal
            is_causal = True
        elif n_tokens == 1:
            # causal 单 token decode：q 看全部 cache；SDPA 的 is_causal 按左上角
            # 对齐的三角 mask 会只看第 0 个 kv，所以这里关掉
            is_causal = False
        else:
            # causal 多 token decode：q 在序列中的绝对位置是
            # (kv_len - n_tokens) + i，不能直接用左上角对齐的 is_causal；
            # 显式构造 mask，让 q 位置 i 允许看 kv 的 [0, (kv_len - n_tokens) + i]。
            attn_mask = self._decode_causal_mask(k, n_tokens, kv_len)
            is_causal = False

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k,
            v,
            is_causal=is_causal,
            dropout_prob=0.0,
            attn_mask=attn_mask,
        )

        return out

    def reset_cache(self) -> None:
        """清空 rolling KV cache（在开始新序列前调用）。"""
        if self.kv_cache is not None:
            self.kv_cache.reset()

    def _ensure_cache(self, k: torch.Tensor) -> RollingKVCache:
        """返回与当前 k 的 lead_dims / n_kv_head / head_dim / dtype / device 匹配的 cache。

        不匹配时重建（重置为新序列）。
        """
        lead_dims: tuple[int, ...] = tuple(k.shape[:-3])
        head_dim: int = k.shape[-1]
        cache: RollingKVCache | None = self.kv_cache
        if (
            cache is None
            or cache.lead_dims != lead_dims
            or cache.n_head != self.n_kv_head
            or cache.head_dim != head_dim
            or cache.capacity != self.max_kv_cache
            or cache.k.dtype != k.dtype
            or cache.k.device != k.device
        ):
            cache = RollingKVCache(
                n_head=self.n_kv_head,
                head_dim=head_dim,
                capacity=self.max_kv_cache,
                lead_dims=lead_dims,
                dtype=k.dtype,
                device=k.device,
            )
            self.kv_cache = cache
        return cache

    def _decode_causal_mask(
        self, k: torch.Tensor, n_tokens: int, kv_len: int
    ) -> torch.Tensor:
        """多 token decode 的 causal mask：q 位置 i 可看 kv 的 <= (kv_len - n_tokens) + i。

        -> bool [*lead_dims, 1, n_tokens, kv_len]（True = 保留）
        """
        q_pos: torch.Tensor = torch.arange(n_tokens, device=k.device)[:, None]
        kv_pos: torch.Tensor = torch.arange(kv_len, device=k.device)[None, :]
        allowed: torch.Tensor = kv_pos <= (kv_len - n_tokens) + q_pos
        lead_dims: tuple[int, ...] = tuple(k.shape[:-3])
        mask: torch.Tensor = allowed.view(*([1] * len(lead_dims)), 1, n_tokens, kv_len)
        return mask.expand(*lead_dims, 1, n_tokens, kv_len)
