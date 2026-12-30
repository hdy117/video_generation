import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryPositionEmbedding3D(nn.Module):
    """3D RoPE（旋转位置编码），作用于 x 流的 q / k（cond 流不旋转）。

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
        # 开头 prefix_tokens 个 token 不参与旋转（cos=1, sin=0，恒等；通用前缀
        # token 用途，当前 DiTCustom 传 0，无前缀 token）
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
    """adaLN-Zero 调制（无状态）：全局条件 c -> (scale, shift, gate)。

    c: [B, 1, d_model]（或 [B, d_model]）全局条件向量（如 timestep embedding token）
    near-zero 初始化（最后一层 normal std=1e-6）：初始 scale/shift/gate ≈ 0 ->
    norm 近似普通 LayerNorm，gate ≈ 0 使残差支路接近恒等（adaLN-Zero）；
    相比精确 0，第一层 MLP 从第 0 步就有非零梯度。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.low_rank: int = max(self.d_model // 8, 1)
        self.md_proj = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.low_rank),
            nn.GELU(),
            nn.Linear(in_features=self.low_rank, out_features=3 * self.d_model),
        )
        self.norm_x = nn.LayerNorm(normalized_shape=d_model, elementwise_affine=False)

        # near-zero init（adaLN-Zero）：只初始化最后一层为近 0（std=1e-6），
        # 保证初始 block 接近恒等，同时第一层 MLP 从第 0 步就有梯度
        nn.init.normal_(self.md_proj[-1].weight, mean=0.0, std=1e-6)
        nn.init.normal_(self.md_proj[-1].bias, mean=0.0, std=1e-6)

    def forward(
        self, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """c -> (scale, shift, gate)，每个 [B, 1, d_model]。"""
        scale, shift, gate = self.md_proj(c).chunk(3, dim=-1)
        return scale, shift, gate

    def adaln_norm(
        self, x: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (modulated_norm(x), gate)：x_mod = (1 + scale) * LN(x) + shift。"""
        scale, shift, gate = self.forward(c)
        x_norm: torch.Tensor = self.norm_x(x)
        return (1.0 + scale) * x_norm + shift, gate


class FinalAdalnZero(nn.Module):
    """Final layer adaLN-Zero（连续条件调制）：c -> (scale, shift)，调制无仿射 LN(x)。

    与 block 内的 AdalnZero 相同的低秩 MLP（d -> d/8 -> 2d，GELU）与 near-zero
    初始化（最后一层 normal std=1e-6）；初始近似普通无仿射 LayerNorm，
    scale/shift 只随条件 c（如 t embedding）变化。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model: int = d_model
        self.low_rank: int = max(self.d_model // 8, 1)
        self.md_proj = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.low_rank),
            nn.GELU(),
            nn.Linear(in_features=self.low_rank, out_features=2 * self.d_model),
        )
        self.norm_x = nn.LayerNorm(normalized_shape=d_model, elementwise_affine=False)

        # near-zero init（adaLN-Zero）：最后一层近 0，初始 scale/shift ≈ 0
        nn.init.normal_(self.md_proj[-1].weight, mean=0.0, std=1e-6)
        nn.init.normal_(self.md_proj[-1].bias, mean=0.0, std=1e-6)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """返回 (1 + scale) * LN(x) + shift；c: [B, 1, d_model]。"""
        scale, shift = self.md_proj(c).chunk(2, dim=-1)
        return (1.0 + scale) * self.norm_x(x) + shift


class DiTBlockCustom(nn.Module):
    """MMDiT 风格 joint attention block：x 流 + cond 流共享一次 SDPA + 各自 FFN。

    从 nn.Module 直接派生（不再继承 AttentionBase；所需的输入校验与基础投影
    直接写在本类中，避免继承引入未使用的死参数）。

    - cond 流是 text token 序列（[B, L_cond, d]）；
      x 流是 latent token（[B, N_x, d]）；两个流拼成一条序列做一次全双向
      joint self-attention（不再有 cross-attention）。
    - 两路 q/k/v 各自独立投影（支持 GQA/MQA：q 宽 d_model，k/v 宽 n_kv_head*d_h）；
      x 流 q/k 可应用 3D RoPE，cond 流不旋转（不同模态，不在同一空间网格）。
    - 每个流有自己的 out_proj 与 FFN，并用 adaLN-Zero 调制（条件 c 是全局向量，
      如 t embedding token [B, 1, d]；x 与 cond 各 2 个 AdalnZero：attn / ffn）。
    - cond_mask / self_mask：key 维 padding mask（True=保留），合并成 joint key
      mask [B, 1, 1, L_cond + N_x] 传给 SDPA；None 表示全部有效。
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        n_kv_head: int = 8,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
    ):
        super().__init__()
        # pre check（与 AttentionBase 的校验规则保持一致）
        if ffn_factor <= 0:
            raise ValueError(
                f"ffn_factor must be greater than 0. ffn_factor={ffn_factor}"
            )
        if not isinstance(ffn_factor, int):
            raise ValueError(f"ffn_factor must be an integer. ffn_factor={ffn_factor}")
        if d_model <= 0:
            raise ValueError(f"d_model must be greater than 0. d_model={d_model}")
        if not (0.0 <= drop_out < 1.0):
            raise ValueError(f"drop_out must be in [0, 1). drop_out={drop_out}")
        if n_head <= 0:
            raise ValueError(f"n_head must be greater than 0. n_head={n_head}")
        if n_kv_head <= 0:
            n_kv_head = n_head
        if n_head % n_kv_head != 0:
            raise ValueError(
                f"n_head must be divisible by n_kv_head. n_head={n_head}, n_kv_head={n_kv_head}"
            )
        if d_model % n_head != 0:
            raise ValueError(
                f"d_model must be divisible by n_head. d_model={d_model}, n_head={n_head}"
            )

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.dropout_prob: float = drop_out
        self.ffn_dim: int = ffn_factor * d_model
        # 每个注意力头的维度；SDPA 的 scale 是乘数，标准值是 1 / sqrt(head_dim)
        self.d_h_model: int = d_model // n_head
        self.scale_value: float = math.sqrt(1.0 / self.d_h_model)

        # qkv 投影：q 宽 d_model，k/v 宽 n_kv_head * d_h（支持 GQA/MQA）
        kv_dim: int = self.n_kv_head * self.d_h_model
        qkv_dim: int = self.d_model + 2 * kv_dim
        self.x_qkv_proj = nn.Linear(in_features=self.d_model, out_features=qkv_dim)
        self.cond_qkv_proj = nn.Linear(in_features=self.d_model, out_features=qkv_dim)

        # 两路输出投影与 FFN（x 流 ffn 宽 ffn_dim；cond 流 ffn_cond 宽 d_model）
        self.atten_out_x_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )
        self.attn_out_cond_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )
        self.ffn_x = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.ffn_dim),
            nn.GELU(),
            nn.Linear(in_features=self.ffn_dim, out_features=self.d_model),
        )
        self.ffn_cond = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=self.d_model),
            nn.GELU(),
            nn.Linear(in_features=self.d_model, out_features=self.d_model),
        )

        # adaLN-Zero：x / cond 各自 attn 与 ffn 两路调制
        self.adaln_x_attn = AdalnZero(d_model=self.d_model)
        self.adaln_x_ffn = AdalnZero(d_model=self.d_model)
        self.adaln_cond_attn = AdalnZero(d_model=self.d_model)
        self.adaln_cond_ffn = AdalnZero(d_model=self.d_model)

    def pre_check_input_(self, x: torch.Tensor) -> None:
        """校验输入：至少 3 维，且最后一维等于 d_model。"""
        if x.ndim < 3:
            raise ValueError(
                f"input tensor must be at least 3-dimensional. input tensor shape={x.shape}"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"ending dimension must be equal to d_model. d_model={self.d_model}, "
                f"ending dimension={x.shape[-1]}"
            )

    def qkv_proj_(
        self,
        x: torch.Tensor,
        qkv_proj: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query, key, value projection（支持 GQA：q 宽 d_model，k/v 宽 kv_dim）。"""
        lead_dims: tuple[int, ...] = tuple(x.shape[:-2])
        n_token: int = x.shape[-2]
        kv_dim: int = self.n_kv_head * self.d_h_model

        # support GQA
        qkv: torch.Tensor = qkv_proj(x)
        q, k, v = qkv.split([self.d_model, kv_dim, kv_dim], dim=-1)

        # [..., n_head, n_token, d_h] / [..., n_kv_head, n_token, d_h]
        q = q.view(*lead_dims, n_token, self.n_head, self.d_h_model).transpose(-3, -2)
        k = k.view(*lead_dims, n_token, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )
        v = v.view(*lead_dims, n_token, self.n_kv_head, self.d_h_model).transpose(
            -3, -2
        )
        return q, k, v

    @staticmethod
    def _mask_to_2d_(
        mask: torch.Tensor | None,
        batch: int,
        length: int,
        name: str,
        device: torch.device,
    ) -> torch.Tensor | None:
        """把 mask 规范成 bool [B, length]（True=保留；浮点按非零→True 处理，
        统一为 SDPA 的 bool 语义，避免浮点被当作 additive mask）；None 原样返回。"""
        if mask is None:
            return None
        m: torch.Tensor = mask
        if m.dtype != torch.bool:
            m = m != 0
        if m.ndim == 4:
            m = m[:, 0, 0, :]
        if m.ndim != 2 or m.shape[0] != batch or m.shape[1] != length:
            raise ValueError(
                f"{name} must be [B, {length}] with B={batch}, got {tuple(mask.shape)}"
            )
        if m.device != device:
            m = m.to(device=device)
        return m

    def _joint_mask_(
        self,
        cond_mask: torch.Tensor | None,
        self_mask: torch.Tensor | None,
        batch: int,
        n_cond: int,
        n_x: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """合并 cond / x 的 key mask -> [B, 1, 1, n_cond + n_x]（True=保留）。"""
        if cond_mask is None and self_mask is None:
            return None
        cm = self._mask_to_2d_(cond_mask, batch, n_cond, "cond_mask", device)
        xm = self._mask_to_2d_(self_mask, batch, n_x, "self_mask", device)
        if cm is None:
            cm = torch.ones(batch, n_cond, dtype=torch.bool, device=device)
        if xm is None:
            xm = torch.ones(batch, n_x, dtype=torch.bool, device=device)
        return torch.cat([cm, xm], dim=1)[:, None, None, :]

    def _forward_impl(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        step_t_cond: torch.Tensor | None,
        cond_mask: torch.Tensor | None,
        self_mask: torch.Tensor | None,
        rope: RotaryPositionEmbedding3D | None,
        dropout_prob: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.pre_check_input_(x)
        self.pre_check_input_(cond)
        if x.ndim != 3 or cond.ndim != 3:
            raise ValueError(
                f"x and cond must be 3D [B, N, d_model], got {tuple(x.shape)} "
                f"and {tuple(cond.shape)}"
            )
        if x.shape[:-2] != cond.shape[:-2]:
            raise ValueError(
                f"x and cond lead dims must match, got {tuple(x.shape)} vs "
                f"{tuple(cond.shape)}"
            )
        batch: int = x.shape[0]
        n_x: int = x.shape[-2]
        n_cond: int = cond.shape[-2]

        # 全局条件 step_t_cond（adaLN）：[B, 1, d_model]；缺省时用 cond 的 token
        # 均值（按 cond_mask 只平均有效 token，避免 padding 污染）
        if step_t_cond is None:
            if cond_mask is None:
                step_t_cond = cond.mean(dim=-2, keepdim=True)
            else:
                cm_mean = self._mask_to_2d_(
                    cond_mask, batch, n_cond, "cond_mask", x.device
                )
                assert cm_mean is not None
                weights = cm_mean.to(dtype=cond.dtype).unsqueeze(-1)
                denom = weights.sum(dim=-2, keepdim=True).clamp(min=1.0)
                step_t_cond = (cond * weights).sum(dim=-2, keepdim=True) / denom
        elif step_t_cond.ndim == 2:
            step_t_cond = step_t_cond[:, None, :]
        if step_t_cond.shape != (batch, 1, self.d_model):
            raise ValueError(
                f"step_t_cond must be [B, 1, d_model]={(batch, 1, self.d_model)}, "
                f"got {tuple(step_t_cond.shape)}"
            )
        if step_t_cond.device != x.device:
            step_t_cond = step_t_cond.to(device=x.device)
        if step_t_cond.dtype != x.dtype:
            step_t_cond = step_t_cond.to(dtype=x.dtype)

        # adaLN 调制后的输入
        x_attn_in, gate_x_attn = self.adaln_x_attn.adaln_norm(x, step_t_cond)
        cond_attn_in, gate_cond_attn = self.adaln_cond_attn.adaln_norm(
            cond, step_t_cond
        )

        # qkv（x 流与 cond 流独立投影；x 流 q/k 应用 3D RoPE）
        q_x, k_x, v_x = self.qkv_proj_(x_attn_in, self.x_qkv_proj)
        q_cond, k_cond, v_cond = self.qkv_proj_(cond_attn_in, self.cond_qkv_proj)
        if rope is not None:
            q_x = rope.rotate(q_x)
            k_x = rope.rotate(k_x)

        # joint attention：序列顺序 [cond tokens, x tokens]
        joint_mask: torch.Tensor | None = self._joint_mask_(
            cond_mask, self_mask, batch, n_cond, n_x, x.device
        )
        attn_output: torch.Tensor = F.scaled_dot_product_attention(
            torch.cat([q_cond, q_x], dim=-2),
            torch.cat([k_cond, k_x], dim=-2),
            torch.cat([v_cond, v_x], dim=-2),
            attn_mask=joint_mask,
            dropout_p=dropout_prob,
            is_causal=False,
            scale=self.scale_value,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        # 合并 head 维度 -> [B, n_cond + n_x, d_model]
        attn_output = attn_output.transpose(-3, -2).reshape(
            batch, n_cond + n_x, self.d_model
        )
        attn_out_cond, attn_out_x = attn_output.split([n_cond, n_x], dim=-2)

        # 残差（adaLN-Zero gate）
        x_residual: torch.Tensor = x + gate_x_attn * self.atten_out_x_proj(attn_out_x)
        cond_residual: torch.Tensor = cond + gate_cond_attn * self.attn_out_cond_proj(
            attn_out_cond
        )

        # FFN（各自 adaLN 调制）
        x_ffn_in, gate_x_ffn = self.adaln_x_ffn.adaln_norm(x_residual, step_t_cond)
        cond_ffn_in, gate_cond_ffn = self.adaln_cond_ffn.adaln_norm(
            cond_residual, step_t_cond
        )
        x_out: torch.Tensor = x_residual + gate_x_ffn * self.ffn_x(x_ffn_in)
        cond_out: torch.Tensor = cond_residual + gate_cond_ffn * self.ffn_cond(
            cond_ffn_in
        )
        return x_out, cond_out

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        c: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding3D | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """joint attention + 双流 FFN（训练；带 dropout 与 RoPE/mask）。

        x:         [B, N_x, d_model]       latent token 流
        cond:      [B, L_cond, d_model]    条件 token 流（text tokens）
        c:         [B, 1, d_model] 或 None   adaLN 全局条件（如 t embedding token）；
                   None 时用 cond.mean(dim=-2) 代替
        cond_mask: None 或 [B, L_cond]     cond key 的 padding mask（True=有效）
        self_mask: None 或 [B, N_x]        x key 的 padding mask（True=有效）
        rope:      None 或 RotaryPositionEmbedding3D（只作用在 x 流 q/k）
        -> (x_out [B, N_x, d_model], cond_out [B, L_cond, d_model])
        """
        return self._forward_impl(
            x,
            cond,
            step_t_cond=c,
            cond_mask=cond_mask,
            self_mask=self_mask,
            rope=rope,
            dropout_prob=self.dropout_prob if self.training else 0.0,
        )

    @torch.no_grad()
    def inference(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        c: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
        rope: RotaryPositionEmbedding3D | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """推理版 forward：无梯度、无 dropout（其余与 forward 完全一致）。"""
        return self._forward_impl(
            x,
            cond,
            step_t_cond=c,
            cond_mask=cond_mask,
            self_mask=self_mask,
            rope=rope,
            dropout_prob=0.0,
        )
