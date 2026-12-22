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
        """Cross-attention 的 Query, key, value projection。

        q 来自 query 序列 x（如视频 latent tokens），k/v 来自条件序列 x_kv
        （如 CLIP 文本 tokens）；两者长度可以不同，各自用各自的 lead_dims：

            x    [..., Lq,  d_model] ──x_norm──► q_proj ─► q [..., n_head,    Lq,  d_h]
            x_kv [..., Lkv, d_model] ──kv_norm─► k_proj ─► k [..., n_kv_head, Lkv, d_h]
                                   └──────────► v_proj ─► v [..., n_kv_head, Lkv, d_h]
        """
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
        """Cross-attention + FFN block。

        q: [..., n_head,    Lq,  d_h]      (来自 x)
        k: [..., n_kv_head, Lkv, d_h]      (来自 x_kv)
        v: [..., n_kv_head, Lkv, d_h]
        attn_mask: None 或可广播到 [..., n_head, Lq, Lkv] 的 bool/additive float mask
        -> [..., Lq, d_model]
        """
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        # scaled dot production -> [..., n_head, Lq, d_h_model]
        # 注意：q 的 token 维是 Lq，k/v 的 token 维是 Lkv（来自 x_kv，可 != Lq）；
        # enable_gqa=True 时 SDPA 把 n_kv_head 组 k/v 广播到 n_head 组 q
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

        流程图（Lq = x 的 token 数，Lkv = x_kv 的 token 数，二者可以不同）：

            x    [..., Lq,  D] ─x_norm─► q_proj ─► q [..., H,   Lq,  d_h] ─┐
            x_kv [..., Lkv, D] ─kv_norm► k_proj ─► k [..., Hkv, Lkv, d_h] ─┼─ SDPA ─► [..., H, Lq, d_h]
                                       └► v_proj ─► v [..., Hkv, Lkv, d_h] ─┘
            attn_mask (可选, 屏蔽 padding) ─────────────────────────────────┘
            SDPA out ─► transpose/reshape ─► [..., Lq, D] ─► atten_out_proj ─► + x
                     ─► attn_out_norm ─► ffn ─► + attn_output ─► out [..., Lq, D]
        """
        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(x_kv)
        if attn_mask is not None:
            attn_mask = self._prepare_attn_mask(
                attn_mask,
                x,
                x_kv.shape[-2],
                n_head=self.n_head,
                n_kv_head=self.n_kv_head,
            )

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
            attn_mask = self._prepare_attn_mask(
                attn_mask,
                x,
                x_kv.shape[-2],
                n_head=self.n_head,
                n_kv_head=self.n_kv_head,
            )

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
        n_head: int | None = None,
        n_kv_head: int | None = None,
    ) -> torch.Tensor:
        """校验并规范化 attn_mask，使其可传给 SDPA。

        通用形状：[..., a, b, n_tokens_kv]
            - 最后一维 = n_tokens_kv（mask 作用在 key/value 的 token 维）
            - b（倒数第二维）= query 位置维：1 或 Lq
            - a（倒数第三维）= head 维：1 / n_kv_head / n_head
              * n_kv_head 维会沿 head 维 repeat_interleave 展开到 n_head
                （GQA：同一组 q heads 共享该 kv head 的 mask；SDPA 只接受
                head=1 或 n_head 的 mask）
            - ...（前面任意维）= lead dims，与 x 的 lead dims 广播匹配
              （每一维为 1 或等于 x 对应维，例如 batch=1 可广播到任意 batch）
        也支持省略维度（左补 1）的简写：
            x 的 lead 维个数 = L 时，
            - rank = L + 3：[*lead, a, b, n_kv]（完整形式）
            - rank = L + 2：[*lead, b, n_kv]（head 缺省为 1）
            - rank = L + 1：[*lead, n_kv]（head、query 缺省为 1）
              - 特例：2D [Lq, n_kv]（当首维不等于 batch 时视为 query mask）
        输出：与 x 同秩的 [*broadcast_lead, head, query, n_tokens_kv]
        dtype：整型（如 text_mask.npy 的 uint8：1=有效，0=padding）转 bool；
               bool 保持；浮点视为 additive 保持原样。
        device：自动迁到与 x 相同 device。

        形状示例（B=2, T=3, Lq=5, Lkv=9, n_head=4, n_kv_head=2）：

            x: [B, Lq, D]（L=1）
            [B, Lkv]            -> [B, 1, 1, Lkv]
            [Lq, Lkv]           -> [1, 1, Lq, Lkv]
            [B, Lq, Lkv]        -> [B, 1, Lq, Lkv]
            [B, 1, 1, Lkv]      -> 原样
            [B, n_kv_head, Lq, Lkv] -> [B, n_head, Lq, Lkv]（GQA 展开）
            [B, n_head, Lq, Lkv]    -> 原样
            x: [B, T, Lq, D]（L=2）
            [B, T, 1, Lq, Lkv]  -> [B, T, 1, Lq, Lkv]
            [B, 1, 1, Lkv]      -> [B, 1, 1, 1, Lkv]（T 维广播）
        """
        if attn_mask.ndim < 2:
            raise ValueError(
                "attn_mask must be 2D/3D/4D or [..., a, b, n_tokens_kv], "
                f"got shape {tuple(attn_mask.shape)}"
            )
        # 最后一维必须等于 kv 序列长度（mask 作用在 key/value 的 token 维）
        if attn_mask.shape[-1] != n_tokens_kv:
            raise ValueError(
                f"attn_mask last dim ({attn_mask.shape[-1]}) must equal "
                f"n_tokens_kv ({n_tokens_kv})"
            )
        mask: torch.Tensor = attn_mask
        # text_mask.npy 是 uint8，SDPA 只接受 bool / float；1 -> True，0 -> False
        # 其他整型（int32/int64 等）同样转 bool；浮点 mask 视为 additive，保持原样
        if not mask.dtype.is_floating_point and mask.dtype != torch.bool:
            mask = mask.bool()

        lead_dims: tuple[int, ...] = tuple(x.shape[:-2])
        n_tokens_q: int = x.shape[-2]
        lead_ndim: int = len(lead_dims)

        # 1) 规范化为 [*lead, head, query, kv]
        if mask.ndim == lead_ndim + 3:
            # [*lead, a, b, kv]：完整形式
            pass
        elif mask.ndim == lead_ndim + 2:
            # [*lead, b, kv]：缺 head 维，补 1
            mask = mask.unsqueeze(lead_ndim)
        elif mask.ndim == lead_ndim + 1:
            if (
                mask.ndim == 2
                and lead_ndim >= 1
                and mask.shape[0] not in (1, lead_dims[0])
                and mask.shape[0] in (1, n_tokens_q)
            ):
                # 2D [Lq, kv]（省略 batch 的 query mask）-> [1, 1, Lq, kv]
                mask = mask[None, None, :, :]
            else:
                # [*lead, kv]：缺 head、query 维，各补 1
                mask = mask.unsqueeze(lead_ndim).unsqueeze(lead_ndim + 1)
        else:
            raise ValueError(
                f"attn_mask must be 2D/3D/4D or [..., a, b, n_tokens_kv], "
                f"got shape {tuple(mask.shape)} for x shape {tuple(x.shape)}"
            )

        # 2) lead dims 必须能广播到 x 的 lead dims（每一维为 1 或相等）
        for i, (m_dim, x_dim) in enumerate(zip(mask.shape[:lead_ndim], lead_dims)):
            if m_dim not in (1, x_dim):
                if i == 0:
                    raise ValueError(
                        f"attn_mask batch ({m_dim}) must be 1 or "
                        f"x batch ({x_dim})"
                    )
                raise ValueError(
                    f"attn_mask lead dim {i} ({m_dim}) must be 1 or "
                    f"x lead dim ({x_dim})"
                )

        # 3) query 维（b）必须为 1 或 Lq
        query_dim: int = mask.shape[lead_ndim + 1]
        if query_dim not in (1, n_tokens_q):
            raise ValueError(
                f"attn_mask query dim ({query_dim}) must be 1 or "
                f"x n_tokens ({n_tokens_q})"
            )

        # 4) head 维（a）：1 / n_kv_head / n_head；n_kv_head 展开到 n_head
        head_dim: int = mask.shape[lead_ndim]
        if n_head is not None:
            allowed_heads: tuple[int, ...] = (
                (1, n_head) if n_kv_head is None else (1, n_kv_head, n_head)
            )
            if head_dim not in allowed_heads:
                raise ValueError(
                    f"attn_mask head dim ({head_dim}) must be one of "
                    f"{allowed_heads}"
                )
            if (
                n_kv_head is not None
                and head_dim == n_kv_head
                and n_kv_head != n_head
            ):
                # SDPA 的 enable_gqa 只接受 head=1 或 n_head 的 mask；
                # per-kv-head mask 沿 head 维展开到 n_head（同一组 q heads 共享）
                repeat: int = n_head // n_kv_head
                mask = mask.repeat_interleave(repeat, dim=lead_ndim)

        # 5) device 对齐
        if mask.device != x.device:
            mask = mask.to(device=x.device)
        return mask
