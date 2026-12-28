"""测试替身：fake logger / fake checkpoint（不真实写盘）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


class FakeMetricsLogger:
    """内存记录每步指标，实现 MetricsLogger。"""

    def __init__(self) -> None:
        self.rows: list[tuple[int, dict[str, float]]] = []
        self.closed: bool = False

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        self.rows.append((step, dict(metrics)))

    def close(self) -> None:
        self.closed = True


class FakeCheckpointStore:
    """内存保存 checkpoint 字典，实现 CheckpointStore。"""

    def __init__(self) -> None:
        self.saved: dict[int, dict[str, Any]] = {}
        self.saved_named: dict[str, dict[str, Any]] = {}
        self.loaded: list[Path] = []

    def save(self, state: dict[str, Any], step: int) -> Path:
        self.saved[step] = state
        return Path(f"memory/step_{step}.pt")

    def save_named(self, state: dict[str, Any], name: str) -> Path:
        self.saved_named[name] = state
        return Path(f"memory/{name}.pt")

    def load(self, path: Path) -> dict[str, Any]:
        self.loaded.append(Path(path))
        step: int = int(Path(path).stem.split("_")[1])
        return self.saved[step]

    def latest(self) -> Path | None:
        if not self.saved:
            return None
        return Path(f"memory/step_{max(self.saved)}.pt")
