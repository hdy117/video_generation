"""Typed configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    repo_id: str
    raw_dir: Path
    allow_patterns: tuple[str, ...] = ("data/*.parquet",)


@dataclass(frozen=True)
class PreprocessConfig:
    output_dir: Path
    target_fps: float = 10.0
    num_frames: int = 50
    frame_width: int = 160
    frame_height: int = 120
    prefer_min_duration_s: float = 5.0
    seed: int = 0
    batch_size: int = 64
    preview_clips: int = 8
    save_clip_files: bool = True


@dataclass(frozen=True)
class DataConfig:
    dataset: DatasetConfig
    preprocess: PreprocessConfig = field(
        default_factory=lambda: PreprocessConfig(Path("data/processed"))
    )


def load_data_config(path: Path) -> DataConfig:
    """Parse the data YAML into dataclasses; reject missing sections early."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a mapping")

    dataset_raw = raw.get("dataset")
    preprocess_raw = raw.get("preprocess")
    if not isinstance(dataset_raw, dict):
        raise ValueError(f"{path}: missing 'dataset' section")
    if not isinstance(preprocess_raw, dict):
        raise ValueError(f"{path}: missing 'preprocess' section")

    dataset = DatasetConfig(
        repo_id=_require_str(dataset_raw, "repo_id", path),
        raw_dir=Path(_require_str(dataset_raw, "raw_dir", path)),
        allow_patterns=tuple(
            dataset_raw.get("allow_patterns", ("data/*.parquet",))
        ),
    )
    preprocess = PreprocessConfig(
        output_dir=Path(_require_str(preprocess_raw, "output_dir", path)),
        target_fps=float(preprocess_raw.get("target_fps", 10.0)),
        num_frames=int(preprocess_raw.get("num_frames", 50)),
        frame_width=int(preprocess_raw.get("frame_width", 160)),
        frame_height=int(preprocess_raw.get("frame_height", 120)),
        prefer_min_duration_s=float(
            preprocess_raw.get("prefer_min_duration_s", 5.0)
        ),
        seed=int(preprocess_raw.get("seed", 0)),
        batch_size=int(preprocess_raw.get("batch_size", 64)),
        preview_clips=int(preprocess_raw.get("preview_clips", 8)),
        save_clip_files=bool(preprocess_raw.get("save_clip_files", True)),
    )
    return DataConfig(dataset=dataset, preprocess=preprocess)


def _require_str(section: dict[str, Any], key: str, path: Path) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: '{key}' must be a non-empty string")
    return value
