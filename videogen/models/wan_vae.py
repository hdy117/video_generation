"""Adapter around the frozen Wan2.1 VAE without modifying its source tree."""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Sequence

import torch
import torch.nn as nn

from videogen.utils.dtypes import SUPPORTED_DTYPES, resolve_dtype


def load_wan_vae_module(path: Path) -> ModuleType:
    """Load wan/modules/vae.py by file path, bypassing wan/__init__.py imports."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Wan2.1 VAE module not found: {path}")
    spec = importlib.util.spec_from_file_location("videogen_wan_vae_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Wan2.1 VAE module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WanVaeAdapter:
    """Frozen Wan2.1 causal 3D VAE with explicit shape validation.

    Wan2.1 compresses video by 4x time and 8x8 space into 16 channels and
    normalizes the latent with pretrained per-channel mean/std. Its encoder
    silently drops frames when T % 4 != 1 (chunking is 1, 4, 4, ...), so this
    adapter rejects such inputs instead of losing frames.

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
        self._device = torch.device(device)
        self._dtype = dtype
        self._z_dim = int(z_dim)
        self._model = model.eval().requires_grad_(False).to(self._device)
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
        """Encode video [B, 3, T, H, W] in [-1, 1] to latent [B, 16, (T-1)//4+1, H/8, W/8]."""
        self._validate_video(video)
        x = video.to(device=self._device, dtype=next(self._model.parameters()).dtype)
        with self._autocast():
            latent = self._model.encode(x, self._scale)
        return latent.float()

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent [B, 16, T_lat, H_lat, W_lat] to video [B, 3, 4*T_lat-3, 8*H_lat, 8*W_lat] in [-1, 1]."""
        self._validate_latent(latent)
        z = latent.to(device=self._device, dtype=next(self._model.parameters()).dtype)
        with self._autocast():
            video = self._model.decode(z, self._scale)
        return video.float().clamp_(-1.0, 1.0)

    def _autocast(self):
        if self._device.type == "cuda" and self._dtype is not torch.float32:
            return torch.amp.autocast("cuda", dtype=self._dtype)
        return contextlib.nullcontext()

    def _validate_video(self, video: torch.Tensor) -> None:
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
        if latent.ndim != 5 or latent.shape[1] != self._z_dim:
            raise ValueError(
                f"latent must have shape [B, {self._z_dim}, T, H, W], "
                f"got {tuple(latent.shape)}"
            )
        if latent.shape[2] < 1:
            raise ValueError("latent must contain at least one time step")
