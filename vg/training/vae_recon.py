"""frozen VAE encode→decode 重建对比：PSNR/SSIM、并排视频与帧网格。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from vg.models.wan_vae import WanVaeAdapter
from vg.utils.metrics import psnr, ssim
from vg.utils.video_io import write_mp4

# 差异图放大倍数：|orig - recon| * gain，便于肉眼观察重建误差
DIFF_GAIN: float = 4.0


@dataclass(frozen=True)
class ReconSample:
    """单条 clip 的 encode→decode 重建结果与产物路径。"""

    index: int
    label: int
    class_name: str
    frames: int
    latent_shape: tuple[int, ...]
    psnr: float
    ssim: float
    psnr_cached_latent: float | None = None
    ssim_cached_latent: float | None = None
    video_path: str | None = None
    grid_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "label": self.label,
            "class_name": self.class_name,
            "frames": self.frames,
            "latent_shape": list(self.latent_shape),
            "psnr": self.psnr,
            "ssim": self.ssim,
            "psnr_cached_latent": self.psnr_cached_latent,
            "ssim_cached_latent": self.ssim_cached_latent,
            "video_path": self.video_path,
            "grid_path": self.grid_path,
        }


@dataclass(frozen=True)
class ReconStats:
    """一组 clip 的 PSNR/SSIM 汇总统计。"""

    num_clips: int
    psnr_mean: float
    psnr_median: float
    psnr_min: float
    psnr_max: float
    ssim_mean: float
    ssim_median: float
    ssim_min: float
    ssim_max: float

    def to_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def summarize(psnrs: Sequence[float], ssims: Sequence[float]) -> ReconStats:
    """对一组 PSNR/SSIM 求 mean / median / min / max。"""
    p: np.ndarray = np.asarray(psnrs, dtype=np.float64)
    s: np.ndarray = np.asarray(ssims, dtype=np.float64)
    if p.size == 0 or s.size == 0 or p.size != s.size:
        raise ValueError("psnrs and ssims must be non-empty and same length")
    return ReconStats(
        num_clips=int(p.size),
        psnr_mean=float(p.mean()),
        psnr_median=float(np.median(p)),
        psnr_min=float(p.min()),
        psnr_max=float(p.max()),
        ssim_mean=float(s.mean()),
        ssim_median=float(np.median(s)),
        ssim_min=float(s.min()),
        ssim_max=float(s.max()),
    )


def frames_to_video(frames: np.ndarray) -> torch.Tensor:
    """uint8 [T, H, W, 3] -> float [1, 3, T, H, W] in [-1, 1]。"""
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(
            f"frames must have shape [T, H, W, 3], got {tuple(frames.shape)}"
        )
    return (
        torch.from_numpy(np.ascontiguousarray(frames))
        .permute(3, 0, 1, 2)
        .float()
        .div_(127.5)
        .sub_(1.0)
        .unsqueeze(0)
    )


def video_to_frames(video: torch.Tensor) -> np.ndarray:
    """float [3, T, H, W] 或 [1, 3, T, H, W] in [-1, 1] -> uint8 [T, H, W, 3]。"""
    if video.ndim == 5:
        video = video[0]
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(
            f"video must have shape [3, T, H, W], got {tuple(video.shape)}"
        )
    x: torch.Tensor = (
        ((video.detach().clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )
    return x.permute(1, 2, 3, 0).cpu().numpy()


def make_diff_frames(
    orig: np.ndarray, recon: np.ndarray, gain: float = DIFF_GAIN
) -> np.ndarray:
    """uint8 原帧/重建帧 -> 放大后的 uint8 绝对差帧（可视化用）。"""
    diff: np.ndarray = np.abs(
        orig.astype(np.float32) - recon.astype(np.float32)
    ) * gain
    return np.clip(diff, 0.0, 255.0).astype(np.uint8)


def _font(size: int = 12) -> ImageFont.ImageFont:
    """加载默认字体；Pillow 新版支持指定字号，旧版回退默认字号。"""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _overlay_label(
    image: Image.Image, xy: tuple[int, int], text: str, font: ImageFont.ImageFont
) -> None:
    """在 image 的 xy 处画黑底白字标签（原地修改）。"""
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font)
    width: int = int(bbox[2] - bbox[0])
    height: int = int(bbox[3] - bbox[1])
    x, y = xy
    draw.rectangle([x, y, x + width + 8, y + height + 8], fill=(0, 0, 0))
    draw.text((x + 4, y + 4 - bbox[1]), text, fill=(255, 255, 255), font=font)


def make_compare_frames(
    orig: np.ndarray,
    recon: np.ndarray,
    psnr_db: float,
    *,
    gain: float = DIFF_GAIN,
) -> np.ndarray:
    """拼并排对比帧 [T, H, 3*W+8, 3]：original | VAE recon | |diff|*gain。"""
    diff: np.ndarray = make_diff_frames(orig, recon, gain)
    font: ImageFont.ImageFont = _font(12)
    height: int = orig.shape[1]
    sep: np.ndarray = np.full((height, 4, 3), 255, dtype=np.uint8)
    labels: tuple[str, str, str] = (
        "original",
        f"VAE recon (PSNR {psnr_db:.2f} dB)",
        f"|diff| x{gain:g}",
    )
    rows: list[np.ndarray] = []
    for t in range(orig.shape[0]):
        panels: list[np.ndarray] = []
        for frames, text in zip((orig, recon, diff), labels, strict=True):
            panel = Image.fromarray(frames[t])
            _overlay_label(panel, (0, 0), text, font)
            panels.append(np.asarray(panel))
        rows.append(
            np.concatenate([panels[0], sep, panels[1], sep, panels[2]], axis=1)
        )
    return np.stack(rows, axis=0)


def save_recon_grid(
    path: Path,
    orig: np.ndarray,
    recon: np.ndarray,
    title: str,
    *,
    num_frames: int = 5,
    gain: float = DIFF_GAIN,
) -> None:
    """保存帧网格 PNG：3 行（original / VAE recon / |diff|*gain）× 均匀采样帧。"""
    diff: np.ndarray = make_diff_frames(orig, recon, gain)
    total: int = orig.shape[0]
    count: int = min(num_frames, total)
    indices: np.ndarray = np.linspace(0, total - 1, count).round().astype(int)
    cell_h, cell_w = orig.shape[1:3]
    sep: int = 4
    header: int = 24
    row_labels: tuple[str, str, str] = ("original", "VAE recon", f"|diff| x{gain:g}")
    width: int = count * cell_w + (count - 1) * sep
    height: int = header + 3 * cell_h + 2 * sep
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title, fill=(0, 0, 0), font=_font(12))
    font: ImageFont.ImageFont = _font(11)
    for row, (frames, label) in enumerate(
        zip((orig, recon, diff), row_labels, strict=True)
    ):
        y: int = header + row * (cell_h + sep)
        for col, frame_index in enumerate(indices):
            x: int = col * (cell_w + sep)
            canvas.paste(Image.fromarray(frames[int(frame_index)]), (x, y))
        _overlay_label(canvas, (0, y), label, font)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def select_demo_indices(
    labels: np.ndarray,
    lengths: np.ndarray,
    classes: Sequence[int],
) -> list[int]:
    """demo clip 选择：每个指定类别的第一条 + 最短/最长 clip（覆盖 T=4k+1 边界）。"""
    selected: list[int] = []
    for cls in classes:
        matches: np.ndarray = np.where(labels == int(cls))[0]
        if matches.size:
            selected.append(int(matches[0]))
    if labels.size:
        selected.append(int(np.argmin(lengths)))
        selected.append(int(np.argmax(lengths)))
    return list(dict.fromkeys(selected))


def select_stats_indices(labels: np.ndarray, per_class: int) -> list[int]:
    """统计 clip 选择：每个类别内均匀抽取最多 per_class 条（确定性）。"""
    if per_class <= 0:
        return []
    selected: list[int] = []
    for cls in np.unique(labels):
        rows: np.ndarray = np.where(labels == cls)[0]
        count: int = min(per_class, rows.size)
        if count == 1:
            picks: np.ndarray = rows[[0]]
        else:
            picks = rows[
                np.linspace(0, rows.size - 1, count).round().astype(int)
            ]
        selected.extend(int(i) for i in np.unique(picks))
    return sorted(set(selected))


class VaeReconRunner:
    """对预处理 clip 做 frozen VAE encode→decode，输出对比视频/网格/指标。"""

    def __init__(
        self,
        vae: WanVaeAdapter,
        *,
        class_names: Sequence[str],
        output_dir: Path,
        fps: float = 10.0,
    ) -> None:
        self.vae = vae
        self.class_names = tuple(class_names)
        self.output_dir = Path(output_dir)
        self.fps = float(fps)
        self.videos_dir = self.output_dir / "videos"
        self.grids_dir = self.output_dir / "grids"

    @torch.no_grad()
    def encode_decode(
        self, frames: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, ...], float, float]:
        """uint8 [T, H, W, 3] -> (recon uint8, latent shape [C,L,H,W], PSNR dB, SSIM)。"""
        video: torch.Tensor = frames_to_video(frames)
        latent: torch.Tensor = self.vae.encode(video)
        recon: torch.Tensor = self.vae.decode(latent)
        orig: torch.Tensor = video[0].cpu()
        rec: torch.Tensor = recon[0].cpu()
        return (
            video_to_frames(rec),
            tuple(int(d) for d in latent.shape[1:]),
            psnr(rec, orig),
            ssim(rec, orig),
        )

    @torch.no_grad()
    def decode_cached_latent(
        self, latent: torch.Tensor, orig_frames: np.ndarray
    ) -> tuple[float, float]:
        """解码缓存 latent（fp16 存储）并与原帧比较，返回 (PSNR dB, SSIM)。"""
        z: torch.Tensor = latent.float().unsqueeze(0)
        recon: torch.Tensor = self.vae.decode(z)
        orig: torch.Tensor = frames_to_video(orig_frames)[0].cpu()
        rec: torch.Tensor = recon[0].cpu()
        return psnr(rec, orig), ssim(rec, orig)

    def run_demo(
        self,
        frames_array: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        indices: Sequence[int],
        *,
        cached_latents: np.ndarray | None = None,
        write_videos: bool = True,
    ) -> list[ReconSample]:
        """对给定 indices 逐条 encode→decode，写并排 MP4 与帧网格 PNG。"""
        samples: list[ReconSample] = []
        for index in indices:
            i: int = int(index)
            frames: int = int(lengths[i])
            clip: np.ndarray = np.array(frames_array[i, :frames])
            recon, latent_shape, psnr_db, ssim_db = self.encode_decode(clip)
            psnr_cached: float | None = None
            ssim_cached: float | None = None
            if cached_latents is not None:
                latent_np: np.ndarray = np.array(
                    cached_latents[i, :, : latent_shape[1]], dtype=np.float32
                )
                psnr_cached, ssim_cached = self.decode_cached_latent(
                    torch.from_numpy(latent_np), clip
                )
            label: int = int(labels[i])
            class_name: str = self.class_names[label]
            stem: str = f"class_{label:02d}_idx_{i:04d}"
            video_rel: str | None = None
            grid_rel: str | None = None
            if write_videos:
                video_path: Path = self.videos_dir / f"{stem}_compare.mp4"
                write_mp4(
                    video_path,
                    make_compare_frames(clip, recon, psnr_db),
                    self.fps,
                )
                video_rel = str(video_path.relative_to(self.output_dir))
                grid_path: Path = self.grids_dir / f"{stem}_grid.png"
                title: str = (
                    f"{class_name} [{i}] T={frames} "
                    f"latent={list(latent_shape)} "
                    f"PSNR={psnr_db:.2f} dB SSIM={ssim_db:.4f}"
                )
                save_recon_grid(grid_path, clip, recon, title)
                grid_rel = str(grid_path.relative_to(self.output_dir))
            samples.append(
                ReconSample(
                    index=i,
                    label=label,
                    class_name=class_name,
                    frames=frames,
                    latent_shape=latent_shape,
                    psnr=psnr_db,
                    ssim=ssim_db,
                    psnr_cached_latent=psnr_cached,
                    ssim_cached_latent=ssim_cached,
                    video_path=video_rel,
                    grid_path=grid_rel,
                )
            )
        return samples

    def run_stats(
        self,
        frames_array: np.ndarray,
        lengths: np.ndarray,
        indices: Sequence[int],
    ) -> ReconStats:
        """对给定 indices 只算 PSNR/SSIM（不写视频），返回汇总统计。"""
        psnrs: list[float] = []
        ssims: list[float] = []
        for index in indices:
            i: int = int(index)
            clip: np.ndarray = np.array(frames_array[i, : int(lengths[i])])
            _, _, psnr_db, ssim_db = self.encode_decode(clip)
            psnrs.append(psnr_db)
            ssims.append(ssim_db)
        return summarize(psnrs, ssims)
