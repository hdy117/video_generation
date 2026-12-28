import torch
import torch.nn as nn
import torch.nn.functional as F

from vg.models.attention_base import AttentionBase


class RotaryPositionEmbedding3D(nn.Module):
    """3D RoPE（旋转位置编码），作用于 self 分支的 q / k。

    把视频 token 在 (T, H, W) 网格上的坐标编码成旋转角度：
      - grid_shape: (T, H, W)（patchify 后的 token 网格，如 (13, 8, 10)）
      - d_head: 每个 head 的维度（必须为正偶数）
      - token 顺序按 (t, h, w) 行主序展开，与 Patchify3D 的 flatten 顺序一致
      - head 维度按 Wan2.1 的方式拆成 t / h / w 三段：
            d_hw = 2 * (d_head // 6)，d_t = d_head - 2 * d_hw
        每段内相邻两维 (2i, 2i+1) 组成一个二维旋转。

    cos / sin 表 [n_tokens, d_head // 2] 在构造时算好并注册为 non-persistent
    buffer（随 .to(device) 移动，不进 state_dict）。

    用法：
        rope = RotaryPositionEmbedding3D(grid_shape=(13, 8, 10), d_head=48)
        q_rot = rope.rotate(q)   # q: [..., n_head, n_tokens, d_head]
    """

    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        d_head: int,
        *,
        theta: float = 10000.0,
        prefix_tokens: int = 0,
    ) -> None:
        super().__init__()
        # pre check
        if len(grid_shape) != 3 or any(int(size) <= 0 for size in grid_shape):
            raise ValueError(
                f"grid_shape must be 3 positive ints (T, H, W), got {grid_shape}"
            )
        if d_head <= 0 or d_head % 2 != 0:
            raise ValueError(f"d_head must be a positive even number, got {d_head}")
        if theta <= 0:
            raise ValueError(f"theta must be positive, got {theta}")
        if prefix_tokens < 0:
            raise ValueError(
                f"prefix_tokens must be >= 0, got {prefix_tokens}"
            )

        self.grid_shape: tuple[int, int, int] = tuple(int(s) for s in grid_shape)  # type: ignore[assignment]
        self.d_head: int = int(d_head)
        self.theta: float = float(theta)
        # 开头 prefix_tokens 个 token 不参与旋转（cos=1, sin=0，恒等）
        self.prefix_tokens: int = int(prefix_tokens)
        self.n_grid_tokens: int = (
            self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
        )
        self.n_tokens: int = self.prefix_tokens + self.n_grid_tokens

        cos: torch.Tensor
        sin: torch.Tensor
        cos, sin = self._build_cos_sin()
        # non-persistent：只是缓存，不写入 state_dict；随 module.to(device) 移动
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _axis_angles(self, size: int, dim: int) -> torch.Tensor:
        """单轴角度表：positions [size] × inv_freq [dim // 2] -> [size, dim // 2]。"""
        if dim == 0:
            return torch.zeros(size, 0, dtype=torch.float32)
        inv_freq: torch.Tensor = 1.0 / (
            self.theta
            ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        positions: torch.Tensor = torch.arange(size, dtype=torch.float32)
        return positions[:, None] * inv_freq[None, :]

    def _build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        """构造 cos / sin 表：[n_tokens, d_head // 2]。"""
        t_grid, h_grid, w_grid = self.grid_shape
        d_hw: int = 2 * (self.d_head // 6)
        d_t: int = self.d_head - 2 * d_hw

        ang_t: torch.Tensor = self._axis_angles(t_grid, d_t)  # [T, d_t/2]
        ang_h: torch.Tensor = self._axis_angles(h_grid, d_hw)  # [H, d_hw/2]
        ang_w: torch.Tensor = self._axis_angles(w_grid, d_hw)  # [W, d_hw/2]

        # [T, H, W, d_head // 2]：每个 token 的 (t, h, w) 坐标决定它的角度
        angles: torch.Tensor = torch.cat(
            [
                ang_t[:, None, None, :].expand(t_grid, h_grid, w_grid, d_t // 2),
                ang_h[None, :, None, :].expand(t_grid, h_grid, w_grid, d_hw // 2),
                ang_w[None, None, :, :].expand(t_grid, h_grid, w_grid, d_hw // 2),
            ],
            dim=-1,
        )
        angles = angles.reshape(self.n_grid_tokens, self.d_head // 2)
        if self.prefix_tokens > 0:
            # leading token 用零角度：cos=1, sin=0 -> 旋转后不变
            pad: torch.Tensor = torch.zeros(
                self.prefix_tokens, self.d_head // 2, dtype=angles.dtype
            )
            angles = torch.cat([pad, angles], dim=0)
        return angles.cos(), angles.sin()

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """对 q / k 应用 RoPE：相邻两维 (2i, 2i+1) 旋转。

        x: [..., n_head, n_tokens, d_head]
        -> [..., n_head, n_tokens, d_head]
        """
        if x.ndim < 2:
            raise ValueError(f"x must be at least 2D, got {tuple(x.shape)}")
        if x.shape[-2] != self.n_tokens:
            raise ValueError(
                f"x n_tokens ({x.shape[-2]}) must equal rope n_tokens "
                f"({self.n_tokens})"
            )
        if x.shape[-1] != self.d_head:
            raise ValueError(
                f"x d_head ({x.shape[-1]}) must equal rope d_head ({self.d_head})"
            )
        cos: torch.Tensor = self.cos.to(device=x.device, dtype=x.dtype)
        sin: torch.Tensor = self.sin.to(device=x.device, dtype=x.dtype)
        x_even: torch.Tensor = x[..., 0::2]
        x_odd: torch.Tensor = x[..., 1::2]
        out_even: torch.Tensor = x_even * cos - x_odd * sin
        out_odd: torch.Tensor = x_even * sin + x_odd * cos
        return torch.stack([out_even, out_odd], dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """同 rotate：x [..., n_head, n_tokens, d_head] -> 同 shape。"""
        return self.rotate(x)


class DiTBlockCustom(AttentionBase):
    """多分支 attention block：2 次 SDPA（self / text）+ 共享 1 个 FFN。

    仿照 self_attention_fast.py 的写法：继承 AttentionBase，复用 q/k/v/out 投影、
    x_norm、attn_out_norm、ffn 与输入校验；结构为 qkv_proj_ → _attn_block_ →
    forward / inference。

    与 SelfAttentionFast 的区别：
      - query 只有一份，来自 x（两个分支共用）；
      - key/value 有两份来源：x（self）、text（cross）；
      - 两个 SDPA 的输出相加后共用同一个 atten_out_proj 和同一个 FFN
        （每层只有 1 个 FFN）；
      - self 分支可选应用 3D RoPE（rope=RotaryPositionEmbedding3D）：只旋转
        self 分支的 q/k，text 分支不在同一空间网格上，不旋转；
      - 时间步 embedding 不再走 cross-attn，由 DiTCustom 直接加到 x_seq 上。

    x:         [..., n_tokens, d_model]
    text:      [..., n_text, d_model]
    text_mask: None 或可广播到 [..., n_tokens, n_text] 的 bool/int mask
               （True/1 = 保留，False/0 = 屏蔽），只作用在 text 分支
    rope:      None 或 RotaryPositionEmbedding3D，只作用在 self 分支
    self_mask: None 或 [B, n_tokens] / [B, 1, 1, n_tokens]（True=有效 token），
               只作用在 self 分支（可变长度 padding 时屏蔽尾部 token）
    ->         [..., n_tokens, d_model]
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            # 两个分支都是双向注意力，没有因果概念
            is_causal=False,
            max_kv_cache=0,
            drop_out=drop_out,
            ffn_factor=ffn_factor,
        )
        # self 分支复用 AttentionBase 的 k_proj / v_proj；
        # text 分支独立的 k/v 投影（n_kv_head 组，支持 GQA/MQA）
        kv_dim: int = self.d_h_model * self.n_kv_head
        self.k_text_proj = nn.Linear(in_features=self.d_model, out_features=kv_dim)
        self.v_text_proj = nn.Linear(in_features=self.d_model, out_features=kv_dim)
        # text 与 x 是不同模态，独立的 LayerNorm（不共用 x_norm 的 affine 参数）
        self.text_norm = nn.LayerNorm(normalized_shape=self.d_model)

    def qkv_proj_(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """两个分支的 Query, key, value projection。

        q 来自 x（两个分支共用）：
            x        [..., n_tokens, d_model] ─x_norm──► q_proj ─► q [..., n_head, n_tokens, d_h]
        k/v 两份来源：
            x        [..., n_tokens, d_model] ─x_norm────► k_proj/v_proj ─► [..., n_kv_head, n_tokens, d_h]
            text     [..., n_text,   d_model] ─text_norm─► k_text_proj/v_text_proj ─► [..., n_kv_head, n_text, d_h]
        """
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        text_shape: torch.Size = text.shape
        lead_dims_text: tuple[int, ...] = tuple(text_shape[:-2])
        n_text: int = text_shape[-2]

        # x norm：q 与 self 分支的 k/v 共用同一份归一化结果
        x_norm: torch.Tensor = self.x_norm(x)

        # q 与 self 分支 k/v
        q: torch.Tensor = self.q_proj_func(x_norm)
        k_self: torch.Tensor = self.k_proj_func(x_norm)
        v_self: torch.Tensor = self.v_proj_func(x_norm)

        # text 分支 k/v（text 先过独立的 text_norm）
        text_norm: torch.Tensor = self.text_norm(text)
        k_text: torch.Tensor = self.k_text_proj(text_norm)
        v_text: torch.Tensor = self.v_text_proj(text_norm)

        # [..., n_head, n_tokens, d_h_model] / [..., n_kv_head, n_tokens, d_h_model]
        q = q.view(*lead_dims, n_tokens, self.n_head, self.d_h_model).transpose(-3, -2)
        k_self = k_self.view(
            *lead_dims, n_tokens, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)
        v_self = v_self.view(
            *lead_dims, n_tokens, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)
        k_text = k_text.view(
            *lead_dims_text, n_text, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)
        v_text = v_text.view(
            *lead_dims_text, n_text, self.n_kv_head, self.d_h_model
        ).transpose(-3, -2)

        return q, k_self, v_self, k_text, v_text

    def _sdpa_(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_prob: float,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """一次 scaled dot product attention。

        q: [..., n_head, n_tokens, d_h]
        k/v: [..., n_kv_head, n_kv, d_h]（n_kv 可以与 n_tokens 不同）
        -> [..., n_head, n_tokens, d_h]
        """
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_prob,
            is_causal=False,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )

    def _attn_block_(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k_self: torch.Tensor,
        v_self: torch.Tensor,
        k_text: torch.Tensor,
        v_text: torch.Tensor,
        dropout_prob: float,
        text_mask: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding3D | None = None,
        self_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """2 次 SDPA + 共享 out_proj + 共享 FFN。

        q: [..., n_head, n_tokens, d_h]
        k_self/v_self: [..., n_kv_head, n_tokens, d_h]
        k_text/v_text: [..., n_kv_head, n_text, d_h]
        text_mask: None 或可广播到 [..., n_head, n_tokens, n_text] 的 mask
        rope: None 或 RotaryPositionEmbedding3D，只对 self 分支的 q/k 做 3D RoPE
        self_mask: None 或可广播到 [..., n_head, n_tokens, n_tokens] 的 mask
                   （可变长度 padding 时屏蔽无效 token 作为 key）
        -> [..., n_tokens, d_model]
        """
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_tokens: int = x_shape[-2]

        # 1) self 分支：q 看 x 自己的 k/v；有 rope 时对 q/k 做 RoPE
        if rope is not None:
            q_self: torch.Tensor = rope.rotate(q)
            k_self_rot: torch.Tensor = rope.rotate(k_self)
        else:
            q_self = q
            k_self_rot = k_self
        attn_self: torch.Tensor = self._sdpa_(
            q_self, k_self_rot, v_self, dropout_prob, attn_mask=self_mask
        )
        attn_self = attn_self.transpose(-3, -2).reshape(
            *lead_dims, n_tokens, self.d_model
        )

        # 2) text 分支：q 看 text 的 k/v（带 padding mask）
        attn_text: torch.Tensor = self._sdpa_(
            q, k_text, v_text, dropout_prob, attn_mask=text_mask
        )
        attn_text = attn_text.transpose(-3, -2).reshape(
            *lead_dims, n_tokens, self.d_model
        )

        # 两个分支相加后共用同一个输出投影 -> 残差
        attn_output: torch.Tensor = x + self.atten_out_proj(
            attn_self + attn_text
        )

        # attn_output norm
        attn_output_norm: torch.Tensor = self.attn_out_norm(attn_output)

        # ffn（共享 1 个）
        out: torch.Tensor = attn_output + self.ffn(attn_output_norm)

        return out

    def _prepare_text_mask_(
        self,
        text_mask: torch.Tensor | None,
        x: torch.Tensor,
        n_text: int,
    ) -> torch.Tensor | None:
        """校验并规范化 text_mask：整型转 bool、2D 扩成 [B, 1, 1, n_text]、对齐 device。"""
        if text_mask is None:
            return None
        mask: torch.Tensor = text_mask
        # text_mask.npy 是 uint8（1=有效，0=padding）；SDPA 只接受 bool/float
        if not mask.dtype.is_floating_point and mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.shape[-1] != n_text:
            raise ValueError(
                f"text_mask last dim ({mask.shape[-1]}) must equal n_text ({n_text})"
            )
        if mask.ndim == 2:
            # [B, n_text] -> [B, 1, 1, n_text]，可广播到 [B, n_head, n_tokens, n_text]
            mask = mask[:, None, None, :]
        if mask.device != x.device:
            mask = mask.to(device=x.device)
        return mask

    def _prepare_self_mask_(
        self,
        self_mask: torch.Tensor | None,
        x: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor | None:
        """校验并规范化 self_mask：[B, n_tokens] -> [B, 1, 1, n_tokens]，bool。"""
        if self_mask is None:
            return None
        mask: torch.Tensor = self_mask
        if not mask.dtype.is_floating_point and mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.shape[-1] != n_tokens:
            raise ValueError(
                f"self_mask last dim ({mask.shape[-1]}) must equal "
                f"n_tokens ({n_tokens})"
            )
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        if mask.device != x.device:
            mask = mask.to(device=x.device)
        return mask

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding3D | None = None,
        self_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """多分支 attention + 共享 FFN block。

        x:         [..., n_tokens, d_model]
        text:      [..., n_text, d_model]
        text_mask: None 或 [..., n_text] 的 bool/int mask（True/1 = 保留），
                   也接受 [B, 1, 1, n_text]；只作用在 text 分支
        rope:      None 或 RotaryPositionEmbedding3D，
                   只对 self 分支的 q/k 做 3D RoPE
        self_mask: None 或 [B, n_tokens] / [B, 1, 1, n_tokens]（True=有效 token），
                   只作用在 self 分支（可变长度 padding 时屏蔽尾部 token）
        ->         [..., n_tokens, d_model]
        """
        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(text)

        # text / self mask
        text_mask = self._prepare_text_mask_(text_mask, x, text.shape[-2])
        self_mask = self._prepare_self_mask_(self_mask, x, x.shape[-2])

        # qkv
        q, k_self, v_self, k_text, v_text = self.qkv_proj_(x, text)

        # attention and ffn output
        out = self._attn_block_(
            x,
            q,
            k_self,
            v_self,
            k_text,
            v_text,
            dropout_prob=self.dropout_prob if self.training else 0.0,
            text_mask=text_mask,
            rope=rope,
            self_mask=self_mask,
        )

        return out

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding3D | None = None,
        self_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """多分支 attention + 共享 FFN block（推理，无梯度、无 dropout）。

        参数与 shape 同 forward。
        """
        # pre check
        self.pre_check_input_(x)
        self.pre_check_input_(text)

        text_mask = self._prepare_text_mask_(text_mask, x, text.shape[-2])
        self_mask = self._prepare_self_mask_(self_mask, x, x.shape[-2])

        q, k_self, v_self, k_text, v_text = self.qkv_proj_(x, text)

        out = self._attn_block_(
            x,
            q,
            k_self,
            v_self,
            k_text,
            v_text,
            dropout_prob=0.0,
            text_mask=text_mask,
            rope=rope,
            self_mask=self_mask,
        )

        return out
