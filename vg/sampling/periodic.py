"""训练期间的周期采样：每 sample_every 步用固定 prompt 生成视频。"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from vg.data.text_cache import TextCache
from vg.interfaces.sampler import Sampler
from vg.models.wan_vae import WanVaeAdapter
from vg.utils import get_logger
from vg.utils.video_io import write_mp4

log = get_logger(__name__)

# 默认固定 prompt 的类别下标：ApplyEyeMakeup / BasketballDunk / PlayingCello / Surfing
DEFAULT_CLASS_INDICES: tuple[int, ...] = (0, 6, 33, 45)


class PeriodicSampler:
    """训练循环的采样回调：__call__(step) 生成固定 prompt 的视频。

    依赖注入：model、sampler（EulerSampler）、text_cache、vae（或 vae_factory
    延迟加载，避免训练全程占用显存）、输出目录、类别下标。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        sampler: Sampler,
        text_cache: TextCache,
        output_dir: Path,
        *,
        vae: WanVaeAdapter | None = None,
        vae_factory: Callable[[], WanVaeAdapter] | None = None,
        class_indices: Sequence[int] = DEFAULT_CLASS_INDICES,
        seed: int = 0,
        num_frames: int = 49,
        fps: float = 10.0,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if vae is None and vae_factory is None:
            raise ValueError("either vae or vae_factory must be provided")
        if len(class_indices) == 0:
            raise ValueError("class_indices must be non-empty")
        self.model: torch.nn.Module = model
        self.sampler: Sampler = sampler
        self.text_cache: TextCache = text_cache
        self.output_dir: Path = Path(output_dir)
        self._vae: WanVaeAdapter | None = vae
        self._vae_factory: Callable[[], WanVaeAdapter] | None = vae_factory
        self.class_indices: tuple[int, ...] = tuple(int(i) for i in class_indices)
        self.seed: int = int(seed)
        self.num_frames: int = int(num_frames)
        self.fps: float = float(fps)
        self.device: torch.device = device

    def _ensure_vae(self) -> WanVaeAdapter:
        """首次采样时才加载 VAE（训练期间不占显存）。"""
        if self._vae is None:
            assert self._vae_factory is not None
            self._vae = self._vae_factory()
        return self._vae

    def _latent_shape(self) -> tuple[int, ...]:
        config = getattr(self.model, "config", None)
        if config is not None:
            return (
                int(config.in_channels),
                int(config.latent_frames),
                int(config.latent_height),
                int(config.latent_width),
            )
        if hasattr(self.model, "in_channels") and hasattr(self.model, "latent_shape"):
            return (int(self.model.in_channels), *map(int, self.model.latent_shape))
        raise ValueError("model must expose latent shape (in_channels / latent_shape)")

    @torch.no_grad()
    def __call__(self, step: int) -> list[Path]:
        """采样全部固定 prompt 并写 MP4，返回写入路径列表。"""
        vae: WanVaeAdapter = self._ensure_vae()
        was_training: bool = self.model.training
        self.model.eval()
        step_dir: Path = self.output_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        latent_shape: tuple[int, ...] = self._latent_shape()
        uncond_embed, uncond_mask = self.text_cache.get(
            self.text_cache.unconditional_row
        )
        paths: list[Path] = []
        records: list[dict[str, object]] = []
        try:
            for class_index in self.class_indices:
                row: int = self.text_cache.canonical_row(class_index)
                prompt: str = self.text_cache.prompt(row)
                cond_embed, cond_mask = self.text_cache.get(row)
                batch: int = 1
                generator: torch.Generator = torch.Generator(
                    device=self.device
                ).manual_seed(self.seed + class_index)
                noise: torch.Tensor = torch.randn(
                    (batch, *latent_shape), device=self.device, generator=generator
                )
                latent: torch.Tensor = self.sampler.sample(
                    self.model,
                    noise,
                    cond_embed.unsqueeze(0).to(self.device),
                    cond_mask.unsqueeze(0).to(self.device),
                    uncond_embed.unsqueeze(0).to(self.device),
                    uncond_mask.unsqueeze(0).to(self.device),
                )
                video: torch.Tensor = vae.decode(latent)
                frames: np.ndarray = (
                    ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5)
                    .round()
                    .to(torch.uint8)
                    .permute(1, 2, 3, 0)
                    .cpu()
                    .numpy()[: self.num_frames]
                )
                path: Path = step_dir / f"class_{class_index:02d}.mp4"
                write_mp4(path, frames, fps=self.fps)
                paths.append(path)
                records.append(
                    {
                        "class_index": class_index,
                        "prompt": prompt,
                        "seed": self.seed + class_index,
                        "video": str(path),
                    }
                )
            (step_dir / "meta.json").write_text(json.dumps(records, indent=2))
        finally:
            if was_training:
                self.model.train()
        log.info(f"sampled {len(paths)} videos at step {step} -> {step_dir}")
        return paths
