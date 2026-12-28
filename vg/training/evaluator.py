"""DiT 评估：flow matching loss、生成样本解码为视频、CLIPScore 与样例 MP4。"""

from __future__ import annotations

import contextlib
import gc
import json
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vg.data.dataset import LatentDataset
from vg.data.text_cache import TextCache
from vg.interfaces.logger import MetricsLogger
from vg.interfaces.sampler import Sampler
from vg.models.clip_image_encoder import ClipImageEncoder
from vg.models.flow import RectifiedFlow, timestep_to_index
from vg.models.wan_vae import WanVaeAdapter
from vg.utils import get_logger
from vg.utils.video_io import write_mp4

log = get_logger(__name__)


def _json_safe(payload: object) -> object:
    """把 NaN/Inf 替换成 None，保证写出合法 JSON。"""
    return json.loads(json.dumps(payload), parse_constant=lambda _: None)


def _model_T(model: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
    """模型带 T_total 时把连续 t 量化成离散 long 索引；否则原样返回。"""
    t_total = getattr(model, "T_total", None)
    return timestep_to_index(t, t_total) if t_total is not None else t


def _eval_autocast(
    device: torch.device, autocast_dtype: torch.dtype | None
) -> AbstractContextManager[None]:
    """评估前向用与训练一致的 bf16/fp16 autocast（与训练速度/数值对齐）。"""
    if autocast_dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=autocast_dtype)
    return contextlib.nullcontext()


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
        autocast_dtype: torch.dtype | None = None,
    ) -> None:
        self.model: torch.nn.Module = model
        self.flow: RectifiedFlow = flow
        self.sampler: Sampler = sampler
        self.vae: WanVaeAdapter | None = vae
        self.clip: ClipImageEncoder | None = clip
        self.device: torch.device = device
        self.autocast_dtype: torch.dtype | None = autocast_dtype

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
            with _eval_autocast(self.device, self.autocast_dtype):
                pred: torch.Tensor = self.model(
                    xt, _model_T(self.model, t), text_embed, text_mask
                )
            losses.append(float(self.flow.loss(pred, target).item()))
        return float(np.mean(losses))

    @torch.no_grad()
    def flow_loss_full(
        self,
        dataset: LatentDataset,
        *,
        batch_size: int = 8,
        seed: int = 0,
        indices: Sequence[int] | None = None,
    ) -> float:
        """在 dataset 全量（或给定 indices 子集）上计算 rectified flow MSE 平均。

        每次调用使用相同 seed 生成 x0 / t，结果确定性可复现、可跨 step 比较。
        """
        return compute_flow_loss_full(
            self.model,
            self.flow,
            dataset,
            device=self.device,
            batch_size=batch_size,
            seed=seed,
            indices=indices,
            autocast_dtype=self.autocast_dtype,
        )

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
        with _eval_autocast(self.device, self.autocast_dtype):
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
        """读取单条 latent shape（C, T, H, W）：优先用模型属性，回退 .config。"""
        config = getattr(self.model, "config", None)
        if config is not None:
            return (
                config.in_channels,
                config.latent_frames,
                config.latent_height,
                config.latent_width,
            )
        if hasattr(self.model, "in_channels") and hasattr(self.model, "latent_shape"):
            return (int(self.model.in_channels), *self.model.latent_shape)
        raise ValueError("model must expose latent shape (in_channels / latent_shape)")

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


@torch.no_grad()
def compute_flow_loss_full(
    model: torch.nn.Module,
    flow: RectifiedFlow,
    dataset: LatentDataset,
    *,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 8,
    seed: int = 0,
    indices: Sequence[int] | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> float:
    """在 dataset 全量（或给定 indices 子集）上计算 rectified flow MSE 平均。

    - 固定 seed 生成 x0 / t，确定性可跨 step 比较
    - 只做 forward，不生成视频、不算 CLIPScore（轻量，适合训练中高频记录）
    """
    if len(dataset) == 0:
        raise ValueError("dataset is empty")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    selected: list[int] = (
        list(range(len(dataset)))
        if indices is None
        else [int(index) for index in indices]
    )
    if len(selected) == 0:
        raise ValueError("indices must be non-empty")
    was_training: bool = model.training
    model.eval()
    # 固定 prompt 选择 RNG，保证同一 seed 下跨调用/跨 step 完全确定性
    reseed = getattr(dataset, "reseed", None)
    if callable(reseed):
        reseed(seed)
    generator: torch.Generator = torch.Generator(device=device).manual_seed(seed)
    total_loss: float = 0.0
    total_count: int = 0
    try:
        for start in range(0, len(selected), batch_size):
            batch_indices: list[int] = selected[start : start + batch_size]
            items: list[dict[str, torch.Tensor]] = [
                dataset[i] for i in batch_indices
            ]
            latent: torch.Tensor = torch.stack(
                [item["latent"] for item in items]
            ).to(device)
            text_embed: torch.Tensor = torch.stack(
                [item["text_embed"] for item in items]
            ).to(device)
            text_mask: torch.Tensor = torch.stack(
                [item["text_mask"] for item in items]
            ).to(device)
            x0: torch.Tensor = torch.randn(
                latent.shape, device=device, generator=generator
            )
            t: torch.Tensor = flow.sample_timesteps(
                latent.shape[0], device, generator=generator
            )
            xt: torch.Tensor = flow.interpolate(x0, latent, t)
            target: torch.Tensor = flow.velocity(x0, latent)
            # 可变长度 test latent：按 valid_frames 构造 latent_mask，只统计有效帧
            latent_frames: int = int(latent.shape[2])
            valid_list: list[int] = []
            for item in items:
                vf = item.get("valid_frames")
                if vf is None:
                    valid_list = []
                    break
                valid_list.append(int(vf))
            latent_mask: torch.Tensor | None = None
            if valid_list and any(v < latent_frames for v in valid_list):
                valid_t: torch.Tensor = torch.tensor(
                    valid_list, dtype=torch.long, device=device
                )
                latent_mask = (
                    torch.arange(latent_frames, device=device).unsqueeze(0)
                    < valid_t.unsqueeze(1)
                )
            T: torch.Tensor = _model_T(model, t)
            if latent_mask is None:
                with _eval_autocast(device, autocast_dtype):
                    pred: torch.Tensor = model(xt, T, text_embed, text_mask)
                batch_loss: float = float(flow.loss(pred, target).item())
                count: int = int(latent.numel())
            else:
                with _eval_autocast(device, autocast_dtype):
                    pred = model(
                        xt, T, text_embed, text_mask, latent_mask=latent_mask
                    )
                diff: torch.Tensor = (pred.float() - target.float()) ** 2
                frame_mask: torch.Tensor = latent_mask[
                    :, None, :, None, None
                ].to(diff.dtype)
                count = int(
                    latent_mask.sum().item()
                    * latent.shape[1]
                    * latent.shape[3]
                    * latent.shape[4]
                )
                batch_loss = float((diff * frame_mask).sum().item() / max(count, 1))
            total_loss += batch_loss * count
            total_count += count
    finally:
        if was_training:
            model.train()
    return total_loss / float(total_count)


@torch.no_grad()
def run_full_eval(
    model: torch.nn.Module,
    flow: RectifiedFlow,
    sampler: Sampler,
    dataset: LatentDataset,
    output_dir: Path,
    *,
    vae: WanVaeAdapter | None = None,
    clip: ClipImageEncoder | None = None,
    device: torch.device = torch.device("cpu"),
    class_indices: Sequence[int] | None = None,
    seed: int = 0,
    loss_batch_size: int = 8,
    step: int | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> EvalReport:
    """全类评估：全量 test flow loss + 每类 1 个视频 + CLIPScore。

    输出 output_dir/class_XX.mp4 与 output_dir/report.json；
    class_indices=None 时覆盖 text_cache 全部类别。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text_cache: TextCache = dataset.text_cache
    if class_indices is None:
        loaded_classes: list[int] = list(range(text_cache.num_classes))
    else:
        loaded_classes = [int(index) for index in class_indices]
    if len(loaded_classes) == 0:
        raise ValueError("class_indices must be non-empty")

    was_training: bool = model.training
    model.eval()
    evaluator = DiTEvaluator(
        model,
        flow,
        sampler,
        vae=vae,
        clip=clip,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    try:
        loss: float = evaluator.flow_loss_full(
            dataset, batch_size=loss_batch_size, seed=seed
        )
        results: list[SampleResult] = []
        for class_index in loaded_classes:
            video_path: Path = output_dir / f"class_{class_index:02d}.mp4"
            results.append(
                evaluator.sample_class(
                    text_cache,
                    class_index,
                    seed=seed + class_index,
                    video_path=video_path,
                )
            )
    finally:
        if was_training:
            model.train()

    scores: list[float] = [
        item.clip_score for item in results if np.isfinite(item.clip_score)
    ]
    report = EvalReport(
        loss=float(loss),
        clip_score=float(np.mean(scores)) if scores else float("nan"),
        num_samples=len(results),
        num_loss_batches=max(1, (len(dataset) + loss_batch_size - 1) // loss_batch_size),
        samples=tuple(results),
    )
    payload: dict[str, object] = report.to_dict()
    if step is not None:
        payload["step"] = int(step)
    (output_dir / "report.json").write_text(
        json.dumps(_json_safe(payload), indent=2)
    )
    return report


class TrainingEvaluator:
    """训练循环的周期评估回调：__call__(step) 覆盖全部类别并返回评估指标。

    - 每个类别 1 个视频（canonical prompt，seed = seed + class_index）
    - 全量 test split flow loss（确定性，可跨 step 比较）
    - CLIPScore 平均
    - 写 output_dir/step_XXXXXX/{class_XX.mp4, report.json} 与 output_dir/history.json
    - 可选把 eval/loss、eval/clip_score 写入 TensorBoard
    """

    def __init__(
        self,
        model: torch.nn.Module,
        flow: RectifiedFlow,
        sampler: Sampler,
        test_dataset: LatentDataset,
        output_dir: Path,
        *,
        vae: WanVaeAdapter | None = None,
        vae_factory: Callable[[], WanVaeAdapter] | None = None,
        clip: ClipImageEncoder | None = None,
        clip_factory: Callable[[], ClipImageEncoder] | None = None,
        class_indices: Sequence[int] | None = None,
        seed: int = 0,
        loss_batch_size: int = 8,
        device: torch.device = torch.device("cpu"),
        tb_logger: MetricsLogger | None = None,
        autocast_dtype: torch.dtype | None = None,
    ) -> None:
        if vae is None and vae_factory is None:
            raise ValueError("either vae or vae_factory must be provided")
        self.model: torch.nn.Module = model
        self.flow: RectifiedFlow = flow
        self.sampler: Sampler = sampler
        self.test_dataset: LatentDataset = test_dataset
        self.output_dir: Path = Path(output_dir)
        self._vae: WanVaeAdapter | None = vae
        self._vae_factory: Callable[[], WanVaeAdapter] | None = vae_factory
        self._clip: ClipImageEncoder | None = clip
        self._clip_factory: Callable[[], ClipImageEncoder] | None = clip_factory
        if class_indices is None:
            self.class_indices: tuple[int, ...] = tuple(
                range(test_dataset.text_cache.num_classes)
            )
        else:
            self.class_indices = tuple(int(index) for index in class_indices)
        if len(self.class_indices) == 0:
            raise ValueError("class_indices must be non-empty")
        self.seed: int = int(seed)
        self.loss_batch_size: int = int(loss_batch_size)
        self.device: torch.device = device
        self.tb_logger: MetricsLogger | None = tb_logger
        self.autocast_dtype: torch.dtype | None = autocast_dtype
        self._history: list[dict[str, object]] = []
        history_path: Path = self.output_dir / "history.json"
        if history_path.is_file():
            loaded: object = json.loads(history_path.read_text())
            if isinstance(loaded, list):
                self._history = [item for item in loaded if isinstance(item, dict)]

    def _ensure_vae(self) -> WanVaeAdapter:
        """首次评估（或上次评估释放后）加载 VAE。"""
        if self._vae is None:
            assert self._vae_factory is not None
            self._vae = self._vae_factory()
        return self._vae

    def _ensure_clip(self) -> ClipImageEncoder | None:
        """首次评估（或上次评估释放后）加载 CLIP 图像编码器。"""
        if self._clip is None and self._clip_factory is not None:
            self._clip = self._clip_factory()
        return self._clip

    def _release_after_eval(self) -> None:
        """评估后释放通过 factory 加载的 VAE/CLIP 显存，避免后续训练 OOM。

        只释放由本对象 factory 构造的实例；外部注入的实例保持原样。
        """
        released: bool = False
        if self._vae is not None and self._vae_factory is not None:
            self._vae = None
            released = True
        if self._clip is not None and self._clip_factory is not None:
            self._clip = None
            released = True
        if released and self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    def __call__(self, step: int) -> dict[str, float]:
        """评估当前 model，返回 {"loss": ..., "clip_score": ...}。"""
        vae: WanVaeAdapter = self._ensure_vae()
        clip: ClipImageEncoder | None = self._ensure_clip()
        step_dir: Path = self.output_dir / f"step_{step:06d}"
        try:
            report: EvalReport = run_full_eval(
                self.model,
                self.flow,
                self.sampler,
                self.test_dataset,
                step_dir,
                vae=vae,
                clip=clip,
                device=self.device,
                class_indices=self.class_indices,
                seed=self.seed,
                loss_batch_size=self.loss_batch_size,
                step=step,
                autocast_dtype=self.autocast_dtype,
            )
        finally:
            # 删除本地引用后再释放 cache，确保 VAE/CLIP 权重确实从 GPU 移除
            del vae, clip
            self._release_after_eval()
        metrics: dict[str, float] = {
            "loss": float(report.loss),
            "clip_score": float(report.clip_score),
        }
        # 更新 history.json（同一 step 覆盖；按 step 排序）
        entry: dict[str, object] = {
            "step": int(step),
            "loss": report.loss,
            "clip_score": (
                report.clip_score if np.isfinite(report.clip_score) else None
            ),
        }
        self._history = [
            item for item in self._history if item.get("step") != step
        ]
        self._history.append(entry)
        self._history.sort(key=lambda item: int(item.get("step", 0)))
        (self.output_dir / "history.json").write_text(
            json.dumps(_json_safe(self._history), indent=2)
        )
        if self.tb_logger is not None:
            self.tb_logger.log(
                step,
                {
                    "eval/loss": report.loss,
                    "eval/clip_score": report.clip_score,
                },
            )
        log.info(
            f"eval step {step}: loss={report.loss:.4f} "
            f"clip_score={report.clip_score:.4f} "
            f"videos={report.num_samples} -> {step_dir}"
        )
        return metrics


class TestLossTracker:
    """轻量训练中 test flow loss 记录器（每个 batch/step 算一次）。

    - 固定取与 batch_size 等大的 test 子集（均匀覆盖 test split，确定性）
    - 初始化时把子集 latent/text_embed/text_mask 以及固定的 x0/t/xt/target
      一次性搬到 GPU 常驻；之后每次 __call__ 只做一次 forward + MSE，无 H2D
    - 写 output_dir/test_loss_history.json 与 TensorBoard `test/loss`
    """

    def __init__(
        self,
        model: torch.nn.Module,
        flow: RectifiedFlow,
        test_dataset: LatentDataset,
        output_dir: Path,
        *,
        seed: int = 0,
        num_samples: int = 0,
        device: torch.device = torch.device("cpu"),
        tb_logger: MetricsLogger | None = None,
        autocast_dtype: torch.dtype | None = None,
    ) -> None:
        if len(test_dataset) == 0:
            raise ValueError("test_dataset is empty")
        self.model: torch.nn.Module = model
        self.flow: RectifiedFlow = flow
        self.test_dataset: LatentDataset = test_dataset
        self.output_dir: Path = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed: int = int(seed)
        self.device: torch.device = device
        self.tb_logger: MetricsLogger | None = tb_logger
        self.autocast_dtype: torch.dtype | None = autocast_dtype
        total: int = len(test_dataset)
        if num_samples <= 0 or num_samples >= total:
            self.indices: list[int] | None = None
        elif num_samples == 1:
            self.indices = [0]
        else:
            # 固定均匀子集（覆盖整个 test 集）
            self.indices = sorted(
                {
                    int(round(i * (total - 1) / (num_samples - 1)))
                    for i in range(num_samples)
                }
            )
        selected: list[int] = (
            list(range(total))
            if self.indices is None
            else list(self.indices)
        )
        self._num_samples: int = len(selected)

        # 预置到 GPU：子集 latent / text_embed / text_mask + 固定 x0/t/xt/target
        with torch.no_grad():
            items: list[dict[str, torch.Tensor]] = [
                test_dataset[i] for i in selected
            ]
            latent: torch.Tensor = torch.stack(
                [item["latent"] for item in items]
            ).to(device)
            self._text_embed: torch.Tensor = torch.stack(
                [item["text_embed"] for item in items]
            ).to(device)
            self._text_mask: torch.Tensor = torch.stack(
                [item["text_mask"] for item in items]
            ).to(device)
            generator: torch.Generator = torch.Generator(
                device=device
            ).manual_seed(seed)
            x0: torch.Tensor = torch.randn(
                latent.shape, device=device, generator=generator
            )
            self._t: torch.Tensor = flow.sample_timesteps(
                latent.shape[0], device, generator=generator
            )
            self._xt: torch.Tensor = flow.interpolate(x0, latent, self._t)
            self._target: torch.Tensor = flow.velocity(x0, latent)
            latent_frames: int = int(latent.shape[2])
            valid_list: list[int] = [
                int(item["valid_frames"])
                if "valid_frames" in item
                else latent_frames
                for item in items
            ]
            if any(v < latent_frames for v in valid_list):
                valid_t: torch.Tensor = torch.tensor(
                    valid_list, dtype=torch.long, device=device
                )
                self._latent_mask: torch.Tensor | None = (
                    torch.arange(latent_frames, device=device).unsqueeze(0)
                    < valid_t.unsqueeze(1)
                )
            else:
                self._latent_mask = None

        self.history_path: Path = self.output_dir / "test_loss_history.json"
        self._history: list[dict[str, object]] = []
        if self.history_path.is_file():
            loaded: object = json.loads(self.history_path.read_text())
            if isinstance(loaded, list):
                self._history = [item for item in loaded if isinstance(item, dict)]

    @property
    def num_samples(self) -> int:
        """实际参与计算的样本条数。"""
        return self._num_samples

    def _forward_model(self) -> torch.Tensor:
        """对 GPU 常驻子集做一次 forward（可变长度时带 latent_mask）。"""
        T: torch.Tensor = _model_T(self.model, self._t)
        if self._latent_mask is None:
            return self.model(self._xt, T, self._text_embed, self._text_mask)
        return self.model(
            self._xt,
            T,
            self._text_embed,
            self._text_mask,
            latent_mask=self._latent_mask,
        )

    def _compute_loss(self, pred: torch.Tensor) -> float:
        """flow MSE loss（可变长度时只统计有效 latent 帧）。"""
        if self._latent_mask is None:
            return float(
                self.flow.loss(pred, self._target).float().item()
            )
        diff: torch.Tensor = (pred.float() - self._target.float()) ** 2
        frame_mask: torch.Tensor = self._latent_mask[
            :, None, :, None, None
        ].to(diff.dtype)
        count: int = int(
            self._latent_mask.sum().item()
            * pred.shape[1]
            * pred.shape[3]
            * pred.shape[4]
        )
        return float((diff * frame_mask).sum().item() / max(count, 1))

    def __call__(self, step: int) -> float:
        """用 GPU 常驻数据做一次 forward，写 test_loss_history.json / TensorBoard。"""
        was_training: bool = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                if self.autocast_dtype is not None and self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=self.autocast_dtype):
                        pred: torch.Tensor = self._forward_model()
                else:
                    pred = self._forward_model()
                loss: float = self._compute_loss(pred)
        finally:
            if was_training:
                self.model.train()
        self._history = [
            item for item in self._history if item.get("step") != step
        ]
        self._history.append({"step": int(step), "loss": float(loss)})
        self._history.sort(key=lambda item: int(item.get("step", 0)))
        self.history_path.write_text(
            json.dumps(_json_safe(self._history), indent=2)
        )
        if self.tb_logger is not None:
            self.tb_logger.log(step, {"test/loss": float(loss)})
        log.info(
            f"test_loss step {step}: loss={loss:.4f} "
            f"samples={self.num_samples}"
        )
        return float(loss)
