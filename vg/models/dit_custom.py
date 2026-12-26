import torch
import torch.nn as nn

from vg.config_types import ModelConfig
from vg.models.dit_block_custom import DiTBlockCustom, RotaryPositionEmbedding3D


class DiTCustom(nn.Module):
    """DiT：patchify → DiTBlockCustom × n_layer（3 分支 SDPA + 共享 FFN）→ unpatchify。

    x:         [B, 16, 13, 15, 20]       latent（Wan2.1 VAE 输出）
    T:         [B] float ∈ [0, 1]        连续时间步（rectified flow）或
               [B] int/long              离散时间步索引（0..T_total-1）
    text:      [B, 77, 512]              CLIP 文本 embedding
    text_mask: [B, 77]                   1/True = 有效 token，0/False = padding
    ->         [B, 16, 13, 15, 20]       预测的 velocity（与输入同 shape）

    patchify：Conv3d(kernel=1×2×2, stride=1×2×2, padding=[0,1,0])，
    H=15 上下各 pad 1 → 16 → token 网格 13 × 8 × 10 = 1,040，patch dim 64。
    self 分支的 q/k 应用 3D RoPE（网格 13×8×10，head dim = d_model // n_head）。
    unpatchify：Linear(d_model → patch_dim) → reshape 回 [B, 16, 13, 16, 20] → 裁掉 pad 行。
    """

    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 8,
        n_kv_head: int | None = None,
        n_layer: int = 7,
        is_causal: bool = False,
        max_kv_cache: int = 0,
        drop_out: float = 0.1,
        ffn_factor: int = 4,
        T_total: int = 25,
    ):
        super().__init__()

        # pre check
        if n_head <= 0:
            raise ValueError("n_head must be greater than 0")
        if n_kv_head is None:
            # 缺省 n_kv_head = n_head（与 AttentionBase 一致；避免 n_head=6 时默认 8 不整除）
            n_kv_head = n_head
        if n_kv_head <= 0:
            raise ValueError("n_kv_head must be greater than 0")
        if n_layer <= 0:
            raise ValueError("n_layer must be greater than 0")
        if d_model <= 0:
            raise ValueError("d_model must be greater than 0")

        self.d_model: int = d_model
        self.n_head: int = n_head
        self.n_kv_head: int = n_kv_head
        self.n_layer: int = n_layer
        self.is_causal: bool = is_causal
        self.max_kv_cache: int = max_kv_cache
        self.T_total: int = T_total

        # patchify / unpatchify 的几何参数（与 Conv3d 的 kernel / stride / padding 对应）
        self.in_channels: int = 16
        self.patch_size: tuple[int, int, int] = (1, 2, 2)
        self.latent_shape: tuple[int, int, int] = (13, 15, 20)  # (T, H, W)
        self.pad_h: int = 1  # padding=[0, 1, 0]：H 上下各 pad 1，15 -> 16
        self.patch_dim: int = (
            self.in_channels
            * self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[2]
        )
        # patchify 后的 token 网格 (T', H', W')：
        #   T' = T // pt
        #   H' = (H + 2 * pad_h - ph) // ph + 1   (15 + 2 - 2) // 2 + 1 = 8
        #   W' = (W - pw) // pw + 1               (20 - 2) // 2 + 1 = 10
        self.grid_shape: tuple[int, int, int] = (
            self.latent_shape[0] // self.patch_size[0],
            (self.latent_shape[1] + 2 * self.pad_h - self.patch_size[1])
            // self.patch_size[1]
            + 1,
            (self.latent_shape[2] - self.patch_size[2]) // self.patch_size[2] + 1,
        )
        self.n_tokens: int = (
            self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
        )
        # DiTTrainer._setup 打印 tokens 时读取 num_tokens（与 DiT 保持一致）
        self.num_tokens: int = self.n_tokens
        # DiTEvaluator / PeriodicSampler 通过 model.config 读取 latent shape
        self.config: ModelConfig = ModelConfig(
            in_channels=self.in_channels,
            patch_size_t=self.patch_size[0],
            patch_size_h=self.patch_size[1],
            patch_size_w=self.patch_size[2],
            dim=self.d_model,
            num_layers=self.n_layer,
            num_heads=self.n_head,
            mlp_ratio=float(ffn_factor),
            dropout=float(drop_out),
            latent_frames=self.latent_shape[0],
            latent_height=self.latent_shape[1],
            latent_width=self.latent_shape[2],
            pad_to_patch_multiple=True,
            text_dim=512,
            text_max_length=77,
        )

        # dit blocks：每个 block 内 3 次 SDPA（self / text / t）+ 共享 1 个 FFN
        self.attn_blocks = nn.ModuleList(
            DiTBlockCustom(
                d_model=d_model,
                n_head=n_head,
                n_kv_head=n_kv_head,
                drop_out=drop_out,
                ffn_factor=ffn_factor,
            )
            for _ in range(self.n_layer)
        )

        # 3D RoPE（self 分支的 q / k）：网格与 patchify 后的 token 顺序一致
        self.rope = RotaryPositionEmbedding3D(
            grid_shape=self.grid_shape,
            d_head=self.d_model // self.n_head,
        )

        # conv3d proj
        self.patchify_fn = nn.Sequential(
            nn.Conv3d(
                in_channels=self.in_channels,
                out_channels=self.d_model,
                kernel_size=list(self.patch_size),
                stride=list(self.patch_size),
                padding=[0, self.pad_h, 0],
            ),
            # nn.BatchNorm3d(
            #     num_features=self.d_model
            # ),  # AI suggest that I should remove this line of code
            nn.GELU(),
        )

        # step t embedding
        self.step_embedding_fn = nn.Embedding(
            num_embeddings=self.T_total,
            embedding_dim=4 * self.d_model,
        )

        # text embedding
        self.text_embedding_fn = nn.Linear(
            in_features=512,
            out_features=self.d_model,
        )

        # 输出头：final norm + Linear(d_model -> patch_dim)
        self.final_norm = nn.LayerNorm(normalized_shape=self.d_model)
        self.head = nn.Linear(
            in_features=self.d_model, out_features=self.patch_dim
        )

    def step_t_2_ratio(self, T: torch.Tensor, T_Total: int) -> torch.Tensor:
        """把时间步统一成 float ratio ∈ [0, 1]。

        int/long 视为离散索引 T / T_Total；float 视为已经是 ratio（clamp 到 [0, 1]）。
        """
        # pre check
        if T.ndim != 1:
            raise ValueError(f"T dim must be 1, but got {T.shape}")
        if T.is_floating_point():
            return T.float().clamp(0.0, 1.0)
        if T.dtype not in (torch.int, torch.long):
            raise ValueError(f"T must be int, long or float, but got {T.dtype}")
        return T.float() / T_Total

    def _t_to_index(self, T: torch.Tensor) -> torch.Tensor:
        """把时间步转成 step_embedding 需要的 long 索引 [B]。

        - int/long：直接当离散索引，校验范围 [0, T_total)
        - float ∈ [0, 1]：量化到 0..T_total-1（rectified flow 连续 t 的离散化）
        """
        if T.ndim != 1:
            raise ValueError(f"T must be 1D, but got {T.shape}")
        if T.is_floating_point():
            return (T.float() * self.T_total).long().clamp(0, self.T_total - 1)
        if T.dtype not in (torch.int, torch.long):
            raise ValueError(f"T must be int, long or float, but got {T.dtype}")
        index: torch.Tensor = T.long()
        if int(index.min()) < 0 or int(index.max()) >= self.T_total:
            raise ValueError(
                f"T index must be in [0, {self.T_total}), got "
                f"min={int(index.min())}, max={int(index.max())}"
            )
        return index

    def get_xt_and_velocity(
        self, x0: torch.Tensor, x1: torch.Tensor, T: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """rectified flow 插值与目标 velocity：支持任意 [B, ...]（如 5D latent）。"""
        # dim check
        if x0.ndim < 2 or x1.ndim < 2:
            raise ValueError(
                f"x0/x1 must have at least 2 dims, got {x0.shape} and {x1.shape}"
            )
        if x0.shape != x1.shape:
            raise ValueError(
                f"x0 and x1 must have the same shape, got {x0.shape} and {x1.shape}"
            )
        batch: int = x0.shape[0]
        if T.ndim != 1 or T.shape[0] != batch:
            raise ValueError(
                f"T must be [B] with B={batch}, got {T.shape}"
            )

        # convert T to t within [0,1] and broadcast over all trailing dims
        t: torch.Tensor = self.step_t_2_ratio(T=T, T_Total=self.T_total)
        t = t.view(batch, *([1] * (x0.ndim - 1))).to(x0.dtype)

        xt: torch.Tensor = (1.0 - t) * x0 + t * x1

        return xt, (x1 - x0)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, N, patch_dim] -> [B, C, T, H_pad, W_pad]（含 H 的 pad 行）。

        patchify 的 Conv3d 用 padding=[0,1,0]：H 上下各 pad 1 行后再按 2×2 切 patch，
        因此 patch 网格的每个 token 覆盖 2×2 的 (h, w) 区域，其中 h 方向包含 pad 行；
        返回的 H_pad = grid_h * ph = 16，需要由调用方裁掉 pad 行。
        """
        batch: int = tokens.shape[0]
        pt, ph, pw = self.patch_size
        gt, gh, gw = self.grid_shape
        # [B, T', H', W', C, pt, ph, pw] -> [B, C, T', pt, H', ph, W', pw]
        x: torch.Tensor = tokens.view(
            batch, gt, gh, gw, self.in_channels, pt, ph, pw
        )
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(batch, self.in_channels, gt * pt, gh * ph, gw * pw)

    def forward(
        self,
        x: torch.Tensor,
        T: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # expect x dim to be [batch, channel, t, h, w]
        if x.ndim != 5:
            raise ValueError(
                f"x dim must be [batch, channel, t, h, w], but got {x.shape}"
            )

        x_shape: torch.Size = x.shape
        batch: int = x_shape[0]
        frames: int = x_shape[2]
        height: int = x_shape[3]
        width: int = x_shape[4]

        # pre check step T：支持 float ∈ [0,1]（flow 连续 t）或 int/long 索引
        if T.ndim != 1 or T.shape[0] != batch:
            raise ValueError(
                f"T must be [B] with B={batch}, got {T.shape}"
            )
        t_index: torch.Tensor = self._t_to_index(T)

        # conv3d proj, [batch, d_model, t, h/2, w/2]
        x_patch: torch.Tensor = self.patchify_fn(x)
        x_patch_shape: torch.Size = x_patch.shape
        n_tokens: int = x_patch_shape[-3] * x_patch_shape[-2] * x_patch_shape[-1]
        if n_tokens != self.n_tokens:
            raise ValueError(
                f"patchify produced {n_tokens} tokens, expected {self.n_tokens} "
                f"(grid {self.grid_shape}); x shape={tuple(x.shape)}"
            )

        # input x sequence, [batch, n_token, d_model]
        x_seq: torch.Tensor = x_patch.view(batch, self.d_model, n_tokens).transpose(
            -2, -1
        )

        # step t embedding, t:[batch, 1], t_embedding:[batch, 1, 4*d_model]
        t = t_index.view(batch, 1)
        t_embedding: torch.Tensor = self.step_embedding_fn(t)
        # [batch, 4, d_model]
        t_embedding = t_embedding.view(batch, 4, self.d_model)

        # text embedding, text:[batch, 77, 512] -> [batch, 77, d_model]
        text_embedding: torch.Tensor = self.text_embedding_fn(text)

        # dit
        for i in range(self.n_layer):
            attn_blk: DiTBlockCustom = self.attn_blocks[i]
            x_seq = attn_blk.forward(
                x_seq,
                text_embedding,
                t_embedding,
                text_mask=text_mask,
                rope=self.rope,
            )

        # 输出头：final norm -> Linear -> unpatchify -> 裁掉 H 的 pad 行
        x_seq = self.final_norm(x_seq)
        x_tokens: torch.Tensor = self.head(x_seq)  # [batch, n_tokens, patch_dim]
        out: torch.Tensor = self._unpatchify(x_tokens)  # [B, C, T, H_pad, W_pad]
        # Conv3d padding=[0,1,0] 在 H 顶部 pad 1 行：有效行是 [pad_h, pad_h + H)
        out = out[:, :, :frames, self.pad_h : self.pad_h + height, :width]
        return out
