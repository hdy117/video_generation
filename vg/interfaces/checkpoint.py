"""CheckpointStore interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class CheckpointStore(Protocol):
    """保存 / 加载训练状态（model、optimizer、scheduler、ema、step）。"""

    def save(self, state: dict[str, Any], step: int) -> Path:
        """保存 step 对应的状态，返回写入路径。"""
        ...

    def save_named(self, state: dict[str, Any], name: str) -> Path:
        """按固定名字保存状态（如 best），返回写入路径。"""
        ...

    def load(self, path: Path) -> dict[str, Any]:
        """加载指定路径的 checkpoint 字典。"""
        ...

    def latest(self) -> Path | None:
        """返回最近一次保存的 checkpoint 路径；没有则返回 None。"""
        ...
