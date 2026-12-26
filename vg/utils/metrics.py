"""训练指标 logger（CSV）与图像质量指标（PSNR / SSIM）。"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from vg.interfaces.logger import MetricsLogger


class CsvMetricsLogger:
    """把每步指标追加写入 metrics.csv（首次写入时写表头）。

    实现 vg.interfaces.logger.MetricsLogger。
    """

    def __init__(self, path: Path) -> None:
        self._path: Path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._columns: list[str] | None = None
        self._file = None
        self._writer: csv.writer | None = None
        # 续跑时沿用已有表头，避免重复 header
        if self._path.is_file() and self._path.stat().st_size > 0:
            with self._path.open(newline="") as handle:
                header = next(csv.reader(handle), None)
            if header:
                self._columns = header
                self._file = self._path.open("a", newline="")
                self._writer = csv.writer(self._file)

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        """追加一行：step + metrics（列顺序由首次 log 的 key 决定）。"""
        if self._writer is None:
            self._columns = ["step", *metrics.keys()]
            self._file = self._path.open("a", newline="")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self._columns)
        assert self._columns is not None
        row: list[object] = [step]
        for column in self._columns[1:]:
            value = metrics.get(column, "")
            row.append(f"{value:.6g}" if isinstance(value, float) else value)
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        """关闭文件句柄。"""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


class TensorBoardMetricsLogger:
    """把每步标量写入 TensorBoard event 文件（实现 MetricsLogger）。

    查看：``tensorboard --logdir <log_dir>``。每个 metrics key 对应一个 scalar
    tag（如 loss / grad_norm / lr / step_time_s / peak_vram_mb）。
    """

    def __init__(self, log_dir: Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._log_dir: Path = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self._log_dir))

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        """写入一步的所有标量并 flush（避免训练中断时丢曲线）。"""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self._writer.add_scalar(key, float(value), step)
        self._writer.flush()

    def close(self) -> None:
        """关闭 SummaryWriter。"""
        self._writer.close()


class CompositeMetricsLogger:
    """把同一份指标分发给多个 MetricsLogger（如 CSV + TensorBoard）。"""

    def __init__(self, loggers: Sequence[MetricsLogger]) -> None:
        self._loggers: list[MetricsLogger] = list(loggers)

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        """依次转发给底层 logger。"""
        for logger in self._loggers:
            logger.log(step, metrics)

    def close(self) -> None:
        """依次关闭底层 logger。"""
        for logger in self._loggers:
            logger.close()


def psnr(pred: torch.Tensor, target: torch.Tensor, *, max_val: float = 1.0) -> float:
    """PSNR（dB）：pred / target 同 shape 的浮点张量（取值范围 [-max_val, max_val] 或 [0, max_val]）。

    这里按数据范围 [-max_val, max_val] 计算：data_range = 2 * max_val。
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have the same shape, got {tuple(pred.shape)} "
            f"vs {tuple(target.shape)}"
        )
    mse: float = float(((pred.float() - target.float()) ** 2).mean().item())
    if mse <= 1e-12:
        return float("inf")
    data_range: float = 2.0 * max_val
    import math

    return 10.0 * math.log10((data_range**2) / mse)


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """1D 高斯核 [size]。"""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    kernel = torch.exp(-(coords**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def ssim(pred: torch.Tensor, target: torch.Tensor, *, max_val: float = 1.0) -> float:
    """结构相似度 SSIM（grayscale，11×11 高斯窗口，data_range = 2*max_val）。

    pred / target: [B, 3, T, H, W] 或 [3, T, H, W] 浮点张量，取值 [-max_val, max_val]。
    -> 全 batch / 全帧平均的标量。
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have the same shape, got {tuple(pred.shape)} "
            f"vs {tuple(target.shape)}"
        )
    if pred.ndim == 4:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    if pred.ndim != 5:
        raise ValueError(
            f"pred must be [B, 3, T, H, W] or [3, T, H, W], got {tuple(pred.shape)}"
        )
    # 灰度化：[B, 3, T, H, W] -> [B*T, 1, H, W]
    weight = torch.tensor([0.299, 0.587, 0.114], device=pred.device, dtype=pred.dtype)
    gray_pred = (pred.float() * weight.view(1, 3, 1, 1, 1)).sum(dim=1)
    gray_target = (target.float() * weight.view(1, 3, 1, 1, 1)).sum(dim=1)
    b, t, h, w = gray_pred.shape
    x = gray_pred.reshape(b * t, 1, h, w)
    y = gray_target.reshape(b * t, 1, h, w)

    kernel_1d = _gaussian_window().to(device=x.device, dtype=x.dtype)
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, 11, 11)
    pad = 5
    mu_x = F.conv2d(x, kernel_2d, padding=pad)
    mu_y = F.conv2d(y, kernel_2d, padding=pad)
    sigma_x2 = F.conv2d(x * x, kernel_2d, padding=pad) - mu_x**2
    sigma_y2 = F.conv2d(y * y, kernel_2d, padding=pad) - mu_y**2
    sigma_xy = F.conv2d(x * y, kernel_2d, padding=pad) - mu_x * mu_y
    data_range: float = 2.0 * max_val
    c1: float = (0.01 * data_range) ** 2
    c2: float = (0.03 * data_range) ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float((numerator / denominator).mean().item())
