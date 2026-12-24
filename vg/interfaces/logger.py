"""MetricsLogger interface."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class MetricsLogger(Protocol):
    """按 step 记录标量指标（如 loss / lr / grad_norm / step_time_s）。"""

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        """记录一步的指标。"""
        ...

    def close(self) -> None:
        """刷新并关闭底层资源。"""
        ...
