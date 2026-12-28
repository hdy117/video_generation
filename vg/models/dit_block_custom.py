from networkx import generate_network_text
import torch
import torch.nn as nn
import torch.nn.functional as F


from vg.models.attention_base import AttentionBase
from vg.models.rolling_cache import RollingKVCache


class RotaryPositionEmbedding3D(nn.Module):
    """3D RoPE（旋转位置编码），作用于 self 分支的 q / k。

    把视频 token 在 (T, H, W) 网格上的坐标编码成旋转角度：
      - grid_shape: (T, H, W)（patchify 后的 token 网格，如 (13, 8, 10)）
      - d_head: 每个 head 的维度（必须为正偶数）
      - token 顺序按 (t, h, w) 行主序展开，与 Patchify3D 的 flatten 顺序一致
      - head 维度按 Wan2.1 的方式拆成 t / h / w 三段：
            d_hw = 2 * (d_head // 6)，d_t = d_head - 2 * d_hw
        每段内相邻两维 (2i, 2i+1) 组成一个二维旋转。

    cos / sin 表 [n_token_x, d_head // 2] 在构造时算好并注册为 non-persistent
    buffer（随 .to(device) 移动，不进 state_dict）。

    用法：
        rope = RotaryPositionEmbedding3D(grid_shape=(13, 8, 10), d_head=48)
        q_rot = rope.rotate(q)   # q: [..., n_head, n_token_x, d_head]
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
            raise ValueError(f"prefix_tokens must be >= 0, got {prefix_tokens}")

        self.grid_shape: tuple[int, int, int] = tuple(int(s) for s in grid_shape)  # type: ignore[assignment]
        self.d_head: int = int(d_head)
        self.theta: float = float(theta)
        # 开头 prefix_tokens 个 token 不参与旋转（cos=1, sin=0，恒等）
        self.prefix_tokens: int = int(prefix_tokens)
        self.n_grid_tokens: int = (
            self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
        )
        self.n_token_x: int = self.prefix_tokens + self.n_grid_tokens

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
            self.theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        positions: torch.Tensor = torch.arange(size, dtype=torch.float32)
        return positions[:, None] * inv_freq[None, :]

    def _build_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        """构造 cos / sin 表：[n_token_x, d_head // 2]。"""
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

        x: [..., n_head, n_token_x, d_head]
        -> [..., n_head, n_token_x, d_head]
        """
        if x.ndim < 2:
            raise ValueError(f"x must be at least 2D, got {tuple(x.shape)}")
        if x.shape[-2] != self.n_token_x:
            raise ValueError(
                f"x n_token_x ({x.shape[-2]}) must equal rope n_token_x "
                f"({self.n_token_x})"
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
        """同 rotate：x [..., n_head, n_token_x, d_head] -> 同 shape。"""
        return self.rotate(x)


class AdalnZero(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        self.md_proj = nn.Linear(
            in_features=self.d_model, out_features=3 * self.d_model
        )

        self.norm_x = nn.LayerNorm(
            normalized_shape=self.d_model, elementwise_affine=False
        )

        # zero init
        nn.init.zeros_(self.md_proj.weight)
        nn.init.zeros_(self.md_proj.bias)

        self.scale: torch.Tensor = None
        self.shift: torch.Tensor = None
        self.gate: torch.Tensor = None

    def forward(self, cond: torch.Tensor) -> None:
        """计算 scale, shift, gate"""
        # md_proj: [B, T, d_model] -> [B, T, 3 * d_model]
        cond_proj: torch.Tensor = self.md_proj(cond)
        # chunk into scale, shift, gate
        self.scale, self.shift, self.gate = cond_proj.chunk(3, dim=-1)

    def get_scale_shift_gate(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """获取 scale, shift, gate"""
        return self.scale, self.shift, self.gate

    def norm(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """模态编码: scale * x + shift"""
        # norm_x: [B, T, d_model]
        norm_x: torch.Tensor = self.norm_x(x)
        x_md = (1.0 + self.scale) * norm_x + self.shift
        return x_md


class DiTBlockCustom(AttentionBase):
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

        # cond and x qkv proj
        self.x_qkv_proj = nn.Linear(
            in_features=self.d_model, out_features=3 * self.d_model
        )
        self.cond_qkv_proj = nn.Linear(
            in_features=self.d_model, out_features=3 * self.d_model
        )

        # attn out proj for cond
        self.attn_out_cond_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )

        # ffn
        self.ffn_cond = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.ffn_dim),
            nn.GELU(),
            nn.Linear(in_features=self.ffn_dim, out_features=self.d_model),
        )

        # adaln zero
        self.adaln_x_attn = AdalnZero(d_model=self.d_model)
        self.adaln_x_ffn = AdalnZero(d_model=self.d_model)
        self.adaln_cond_attn = AdalnZero(d_model=self.d_model)
        self.adaln_cond_ffn = AdalnZero(d_model=self.d_model)

    def qkv_proj_(
        self,
        x: torch.Tensor,
        qkv_proj: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query, key, value projection."""
        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_token_x: int = x_shape[-2]

        # q, k, v projection -> [..., n_token_x, d_model] / [..., n_token_x, n_kv_head * d_h_model]
        qkv: torch.Tensor = qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # [..., n_head, n_token_x, d_h_model] / [..., n_kv_head, n_token_x, d_h_model]
        q = q.view(*lead_dims, n_token_x, self.n_head, self.d_h_model).transpose(-3, -2)
        k = k.view(*lead_dims, n_token_x, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )
        v = v.view(*lead_dims, n_token_x, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )

        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Self-attention + FFN block。

        x: [..., n_token_x, d_model] -> [..., n_token_x, d_model]
        """
        # pre check
        self.pre_check_input_(x)

        # dims
        x_shape: torch.Size = x.shape
        lead_dims: tuple[int, ...] = tuple(x_shape[:-2])
        n_token_x: int = x_shape[-2]

        cond_shape: torch.Size = cond.shape
        n_token_cond: int = cond_shape[-2]

        # total token
        n_token_all = n_token_x + n_token_cond

        # modulate x and cond
        x_norm: torch.Tensor = self.adaln_x_attn.norm(x)
        cond_norm: torch.Tensor = self.adaln_cond_attn.norm(cond)

        # qkv
        q, k, v = self.qkv_proj_(x_norm, self.x_qkv_proj)
        q_cond, k_cond, v_cond = self.qkv_proj_(cond_norm, self.cond_qkv_proj)

        # scaled dot production -> [..., n_head, n_token_all, d_h_model]
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            torch.cat([q_cond, q], dim=-2),
            torch.cat([k_cond, k], dim=-2),
            torch.cat([v_cond, v], dim=-2),
            attn_mask=None,
            dropout_p=self.dropout_prob if self.training else 0.0,
            is_causal=self.is_causal,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        # 合并 head 维度 -> [..., n_token_all, d_model]
        attn_output: torch.Tensor = attn_output.transpose(-3, -2).reshape(
            *lead_dims,
            n_token_all,
            self.d_model,
        )

        # split attn output value
        attn_out_cond, attn_out_x = attn_output.split([n_token_cond, n_token_x], dim=-2)

        # residual for cond and x
        x_residual = x + self.adaln_x_attn.gate * self.atten_out_proj(attn_out_x)
        codn_residual: torch.Tensor = (
            cond + self.adaln_cond_attn.gate * self.attn_out_cond_proj(attn_out_cond)
        )

        # attn_output norm
        x_out_norm: torch.Tensor = self.adaln_x_ffn.norm_x(x_residual)
        cond_out_norm: torch.Tensor = self.adaln_cond_ffn.norm_x(codn_residual)

        # ffn
        x_out: torch.Tensor = x_residual + self.adaln_x_ffn.gate * self.ffn(x_out_norm)
        cond_out: torch.Tensor = (
            codn_residual + self.adaln_cond_ffn.gate * self.ffn_cond(cond_out_norm)
        )

        return x_out, cond_out

    @torch.no_grad()
    def inference(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention + FFN block（推理）。

        x: [..., n_token_x, d_model] -> [..., n_token_x, d_model]

        max_kv_cache == 0 时不使用 cache（等价于 forward）；
        max_kv_cache > 0 时把 k/v 写入 rolling KV cache（最多保留最近
        max_kv_cache 个 token），支持 prefill（多 token）与逐 token decode。
        """
        # pre check
        self.pre_check_input_(x)

        q, k, v = self.qkv_proj_(x)
        n_token_x: int = k.shape[-2]
        kv_len: int = n_token_x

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
        # kv_len = 6, n_token_x = 2；行 = q 位置 i，列 = kv 位置）：
        #
        #   kv_pos:  0  1  2  3 | 4  5
        #            └── 历史 ──┘ └ 新 chunk ┘
        #   q0 (i=0): 1  1  1  1 | 1  0    ← 可看 0..(kv_len-n_token_x)+0 = 0..4
        #   q1 (i=1): 1  1  1  1 | 1  1    ← 可看 0..(kv_len-n_token_x)+1 = 0..5
        #
        # 1 = 保留（True），0 = 屏蔽（False）；公式：kv_pos <= (kv_len - n_token_x) + i
        # 缓存回绕后 kv 里是「最近 capacity 个 token」，最后 n_token_x 个仍是本次
        # chunk，所以同一公式依然成立。
        # ------------------------------------------------------------------
        attn_mask: torch.Tensor | None = None
        if not self.is_causal:
            # 非 causal：每个 query 看全部 cache（历史 + 本次 chunk）
            is_causal = False
        elif not had_history:
            # causal prefill：只有本次的 token（q_len == kv_len），直接用 SDPA 的 is_causal
            is_causal = True
        elif n_token_x == 1:
            # causal 单 token decode：q 看全部 cache；SDPA 的 is_causal 按左上角
            # 对齐的三角 mask 会只看第 0 个 kv，所以这里关掉
            is_causal = False
        else:
            # causal 多 token decode：q 在序列中的绝对位置是
            # (kv_len - n_token_x) + i，不能直接用左上角对齐的 is_causal；
            # 显式构造 mask，让 q 位置 i 允许看 kv 的 [0, (kv_len - n_token_x) + i]。
            attn_mask = self._decode_causal_mask(k, n_token_x, kv_len)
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
        self, k: torch.Tensor, n_token_x: int, kv_len: int
    ) -> torch.Tensor:
        """多 token decode 的 causal mask：q 位置 i 可看 kv 的 <= (kv_len - n_token_x) + i。

        -> bool [*lead_dims, 1, n_token_x, kv_len]（True = 保留）
        """
        q_pos: torch.Tensor = torch.arange(n_token_x, device=k.device)[:, None]
        kv_pos: torch.Tensor = torch.arange(kv_len, device=k.device)[None, :]
        allowed: torch.Tensor = kv_pos <= (kv_len - n_token_x) + q_pos
        lead_dims: tuple[int, ...] = tuple(k.shape[:-3])
        mask: torch.Tensor = allowed.view(*([1] * len(lead_dims)), 1, n_token_x, kv_len)
        return mask.expand(*lead_dims, 1, n_token_x, kv_len)
