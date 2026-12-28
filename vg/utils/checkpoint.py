"""基于 torch.save 的 CheckpointStore 实现。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


class TorchCheckpointStore:
    """把训练状态保存为 {directory}/step_{step}.pt；latest() 取最大 step。

    实现 vg.interfaces.checkpoint.CheckpointStore。
    """

    def __init__(self, directory: Path) -> None:
        self._directory: Path = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)

    @property
    def directory(self) -> Path:
        return self._directory

    def save(self, state: dict[str, Any], step: int) -> Path:
        """先写临时文件再原子替换，避免中断留下损坏的 checkpoint。"""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        return self._save_atomic(state, f"step_{step}.pt")

    def save_named(self, state: dict[str, Any], name: str) -> Path:
        """按固定名字保存（如 best.pt），同样原子替换。"""
        if not name or "/" in name or ".." in name:
            raise ValueError(f"invalid checkpoint name: {name!r}")
        return self._save_atomic(state, f"{name}.pt")

    def _save_atomic(self, state: dict[str, Any], filename: str) -> Path:
        """torch.save → 临时文件 → os.replace 原子替换。"""
        target: Path = self._directory / filename
        tmp: Path = self._directory / f"{filename}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, target)
        return target

    def load(self, path: Path) -> dict[str, Any]:
        """加载 checkpoint（CPU 上反序列化，调用方自行移动到 device）。"""
        if not Path(path).is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            raise ValueError(f"checkpoint must be a dict, got {type(state)}")
        return state

    def latest(self) -> Path | None:
        """返回 step 最大的 step_*.pt；没有则 None。"""
        best: tuple[int, Path] | None = None
        for path in self._directory.glob("step_*.pt"):
            try:
                step = int(path.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if best is None or step > best[0]:
                best = (step, path)
        return best[1] if best is not None else None
