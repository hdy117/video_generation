"""DiT 评估：flow matching loss、生成样本解码为视频、CLIPScore 与样例 MP4。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vg.data.dataset import LatentDataset
from vg.data.text_cache import TextCache
from vg.interfaces.sampler import Sampler
from vg.models.clip_image_encoder import ClipImageEncoder
from vg.models.flow import RectifiedFlow
from vg.models.wan_vae import WanVaeAdapter
from vg.utils.video_io import write_mp4


@dataclass(frozen=True)
class SampleResult:
    """单个生成样本的结果。"""

    class_index: int
    prompt: str
    seed: int
    clip_score: float
    video_path: str | None


@dataclass(frozen=True)
class EvalReport:
    """一次评估的指标汇总。"""

    loss: float
    clip_score: float
    num_samples: int
    num_loss_batches: int
    samples: tuple[SampleResult, ...]

    def to_dict(self) -> dict[str, object]:
        """转成可写 JSON 的 dict。"""
        return {
            "loss": self.loss,
            "clip_score": self.clip_score,
            "num_samples": self.num_samples,
            "num_loss_batches": self.num_loss_batches,
            "samples": [
                {
                    "class_index": item.class_index,
                    "prompt": item.prompt,
                    "seed": item.seed,
                    "clip_score": item.clip_score,
                    "video_path": item.video_path,
                }
                for item in self.samples
            ],
        }


class DiTEvaluator:
    """评估 DiT：test 集 flow loss + 按类 canonical prompt 采样 + CLIPScore。

    依赖注入：model、flow、sampler（EulerSampler）、可选 vae（解码为视频）、
    可选 clip（CLIPScore）、device。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        flow: RectifiedFlow,
        sampler: Sampler,
        *,
        vae: WanVaeAdapter | None = None,
        clip: ClipImageEncoder | None = None,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model: torch.nn.Module = model
        self.flow: RectifiedFlow = flow
        self.sampler: Sampler = sampler
        self.vae: WanVaeAdapter | None = vae
        self.clip: ClipImageEncoder | None = clip
        self.device: torch.device = device

    @torch.no_grad()
    def flow_loss(
        self,
        dataset: LatentDataset,
        *,
        batch_size: int = 4,
        num_batches: int = 1,
        seed: int = 0,
    ) -> float:
        """在 dataset 上随机抽 batch 计算 rectified flow MSE 平均值。"""
        if len(dataset) == 0:
            raise ValueError("dataset is empty")
        if batch_size <= 0 or num_batches <= 0:
            raise ValueError("batch_size and num_batches must be positive")
        self.model.eval()
        generator: torch.Generator = torch.Generator(
            device=self.device
        ).manual_seed(seed)
        # 索引采样在 CPU 上做（torch.randint 的 generator device 必须与目标张量一致）
        index_rng = np.random.default_rng(seed)
        losses: list[float] = []
        for _ in range(num_batches):
            count: int = min(batch_size, len(dataset))
            indices: list[int] = index_rng.integers(
                0, len(dataset), size=count
            ).tolist()
            items: list[dict[str, torch.Tensor]] = [dataset[i] for i in indices]
            latent: torch.Tensor = torch.stack(
                [item["latent"] for item in items]
            ).to(self.device)
            text_embed: torch.Tensor = torch.stack(
                [item["text_embed"] for item in items]
            ).to(self.device)
            text_mask: torch.Tensor = torch.stack(
                [item["text_mask"] for item in items]
            ).to(self.device)
            x0: torch.Tensor = torch.randn(
                latent.shape, device=self.device, generator=generator
            )
            t: torch.Tensor = self.flow.sample_timesteps(
                latent.shape[0], self.device, generator=generator
            )
            xt: torch.Tensor = self.flow.interpolate(x0, latent, t)
            target: torch.Tensor = self.flow.velocity(x0, latent)
            pred: torch.Tensor = self.model(xt, t, text_embed, text_mask)
            losses.append(float(self.flow.loss(pred, target).item()))
        return float(np.mean(losses))

    @torch.no_grad()
    def sample_class(
        self,
        text_cache: TextCache,
        class_index: int,
        *,
        seed: int = 0,
        video_path: Path | None = None,
    ) -> SampleResult:
        """用某类 canonical prompt 从噪声采样一条视频并算 CLIPScore。

        采样：EulerSampler（CFG：cond = canonical prompt，uncond = 空 prompt 行）。
        """
        if class_index < 0 or class_index >= text_cache.num_classes:
            raise ValueError(
                f"class_index {class_index} out of range [0, {text_cache.num_classes})"
            )
        self.model.eval()
        row: int = text_cache.canonical_row(class_index)
        prompt: str = text_cache.prompt(row)
        cond_embed, cond_mask = text_cache.get(row)
        uncond_embed, uncond_mask = text_cache.get(text_cache.unconditional_row)
        cond_embed = cond_embed.unsqueeze(0).to(self.device)
        cond_mask = cond_mask.unsqueeze(0).to(self.device)
        uncond_embed = uncond_embed.unsqueeze(0).to(self.device)
        uncond_mask = uncond_mask.unsqueeze(0).to(self.device)

        # 形状：[1, C, T, H, W]，取自模型配置的 latent shape
        latent_shape: tuple[int, ...] = self._latent_shape()
        generator: torch.Generator = torch.Generator(device=self.device).manual_seed(
            seed
        )
        noise: torch.Tensor = torch.randn(
            (1, *latent_shape), device=self.device, generator=generator
        )
        latent: torch.Tensor = self.sampler.sample(
            self.model,
            noise,
            cond_embed,
            cond_mask,
            uncond_embed,
            uncond_mask,
        )
        clip_score: float = float("nan")
        if self.vae is not None:
            video: torch.Tensor = self.vae.decode(latent)  # [1, 3, T, H, W] in [-1, 1]
            frames: np.ndarray = (
                ((video[0].clamp(-1.0, 1.0) + 1.0) * 127.5)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .cpu()
                .numpy()
            )
            if video_path is not None:
                write_mp4(Path(video_path), frames, fps=10.0)
            if self.clip is not None:
                clip_score = self._clip_score(frames, prompt)
        return SampleResult(
            class_index=class_index,
            prompt=prompt,
            seed=seed,
            clip_score=clip_score,
            video_path=str(video_path) if video_path is not None else None,
        )

    def evaluate(
        self,
        dataset: LatentDataset,
        *,
        class_indices: list[int],
        seed: int = 0,
        loss_batches: int = 1,
        loss_batch_size: int = 4,
        video_dir: Path | None = None,
    ) -> EvalReport:
        """完整评估：flow loss + 每个 class 采样一条 + CLIPScore 平均。"""
        loss: float = self.flow_loss(
            dataset,
            batch_size=loss_batch_size,
            num_batches=loss_batches,
            seed=seed,
        )
        text_cache: TextCache = dataset.text_cache
        results: list[SampleResult] = []
        for class_index in class_indices:
            video_path: Path | None = None
            if video_dir is not None:
                video_path = Path(video_dir) / f"class_{class_index:02d}_seed_{seed}.mp4"
            results.append(
                self.sample_class(
                    text_cache, class_index, seed=seed, video_path=video_path
                )
            )
        scores: list[float] = [
            item.clip_score for item in results if np.isfinite(item.clip_score)
        ]
        return EvalReport(
            loss=loss,
            clip_score=float(np.mean(scores)) if scores else float("nan"),
            num_samples=len(results),
            num_loss_batches=loss_batches,
            samples=tuple(results),
        )

    def _latent_shape(self) -> tuple[int, ...]:
        """从模型配置读取单条 latent shape（C, T, H, W）。"""
        config = getattr(self.model, "config", None)
        if config is None:
            raise ValueError("model must expose a .config (ModelConfig)")
        return (
            config.in_channels,
            config.latent_frames,
            config.latent_height,
            config.latent_width,
        )

    def _clip_score(self, frames: np.ndarray, prompt: str) -> float:
        """CLIPScore：取 4 帧均匀采样，图像 embedding 与文本 embedding 的 cosine 平均。"""
        assert self.clip is not None
        num_frames: int = frames.shape[0]
        indices: np.ndarray = np.linspace(0, num_frames - 1, 4).round().astype(int)
        image_embed: torch.Tensor = self.clip.encode_images(
            [frames[int(index)] for index in indices]
        )  # [4, D] L2-normalized
        text_embed: torch.Tensor = self.clip.encode_texts([prompt])  # [1, D]
        cos: torch.Tensor = (image_embed * text_embed).sum(dim=-1)
        return float(cos.mean().item())
