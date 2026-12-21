"""frozen Wan2.1 VAE 的适配器；不修改 vae/wan2.1/ 源码。"""

from __future__ import annotations

import contextlib
from contextlib import AbstractContextManager
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Sequence

import torch
import torch.nn as nn

from vg.utils.dtypes import SUPPORTED_DTYPES, resolve_dtype


def load_wan_vae_module(path: Path) -> ModuleType:
    """按文件路径加载 wan/modules/vae.py，绕过 wan/__init__.py 的重型导入。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Wan2.1 VAE module not found: {path}")
    spec = importlib.util.spec_from_file_location("vg_wan_vae_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Wan2.1 VAE module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WanVaeAdapter:
    """frozen Wan2.1 causal 3D VAE，带显式 shape 校验。

    Wan2.1 把视频按时间 4×、空间 8×8 压到 16 通道，并用预训练 per-channel
    mean/std 标准化 latent。原生 encoder 在 T % 4 != 1 时按 1,4,4,... 分块会
    静默丢帧，所以本 adapter 直接拒绝这类输入（抛 ValueError）。

    video:  float [B, 3, T, H, W] in [-1, 1], T % 4 == 1, H % 8 == 0, W % 8 == 0
            -> latent: float [B, 16, (T - 1) // 4 + 1, H // 8, W // 8]
    latent: float [B, 16, T_lat, H_lat, W_lat]
            -> video:  float [B, 3, 4 * T_lat - 3, 8 * H_lat, 8 * W_lat] in [-1, 1]
    """

    spatial_stride = 8
    temporal_stride = 4

    def __init__(
        self,
        model: nn.Module,
        scale: Sequence[torch.Tensor],
        *,
        device: str,
        dtype: torch.dtype = torch.float32,
        z_dim: int = 16,
    ) -> None:
        if len(scale) != 2:
            raise ValueError("scale must contain [mean, 1/std]")
        if dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"unsupported dtype {dtype!r}")
        self._device: torch.device = torch.device(device)
        self._dtype: torch.dtype = dtype
        self._z_dim: int = int(z_dim)
        # 冻结参数并切到 eval 模式：VAE 只做离线编码/解码
        self._model = model.eval().requires_grad_(False).to(self._device)
        # scale = [mean, 1/std]，用于 latent 标准化/反标准化
        self._scale = [tensor.to(self._device) for tensor in scale]

    @property
    def z_dim(self) -> int:
        return self._z_dim

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """编码视频 [B, 3, T, H, W] ∈ [-1, 1] -> latent [B, 16, (T-1)//4+1, H/8, W/8]。"""
        self._validate_video(video)
        # 权重是 fp32，输入转成权重 dtype 后在 autocast 下计算
        x: torch.Tensor = video.to(
            device=self._device, dtype=next(self._model.parameters()).dtype
        )
        with self._autocast():
            latent: torch.Tensor = self._model.encode(x, self._scale)
        return latent.float()

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """解码 latent [B, 16, T_lat, H_lat, W_lat] -> 视频 [B, 3, 4*T_lat-3, 8*H_lat, 8*W_lat] ∈ [-1, 1]。"""
        self._validate_latent(latent)
        z: torch.Tensor = latent.to(
            device=self._device, dtype=next(self._model.parameters()).dtype
        )
        with self._autocast():
            video: torch.Tensor = self._model.decode(z, self._scale)
        return video.float().clamp_(-1.0, 1.0)

    def _autocast(self) -> AbstractContextManager[None]:
        """bf16/fp16 时返回 CUDA autocast 上下文；fp32 或 CPU 时为空上下文。"""
        if self._device.type == "cuda" and self._dtype is not torch.float32:
            return torch.amp.autocast("cuda", dtype=self._dtype)
        return contextlib.nullcontext()

    def _validate_video(self, video: torch.Tensor) -> None:
        """校验视频 shape / 取值；违反 T=4k+1 等硬约束直接抛 ValueError。"""
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(
                "video must have shape [B, 3, T, H, W], "
                f"got {tuple(video.shape)}"
            )
        _, _, frames, height, width = video.shape
        if frames < 1 or frames % 4 != 1:
            raise ValueError(
                f"video length must satisfy T % 4 == 1 (got T={frames}); "
                "Wan2.1 drops frames otherwise"
            )
        if height % self.spatial_stride != 0 or width % self.spatial_stride != 0:
            raise ValueError(
                f"H and W must be divisible by 8, got H={height}, W={width}"
            )

    def _validate_latent(self, latent: torch.Tensor) -> None:
        """校验 latent shape：必须是 [B, z_dim, T_lat, H_lat, W_lat] 且 T_lat >= 1。"""
        if latent.ndim != 5 or latent.shape[1] != self._z_dim:
            raise ValueError(
                f"latent must have shape [B, {self._z_dim}, T, H, W], "
                f"got {tuple(latent.shape)}"
            )
        if latent.shape[2] < 1:
            raise ValueError("latent must contain at least one time step")
