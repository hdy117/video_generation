"""Tests for YAML -> dataclass config loading and dataset download orchestration."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vidgen.config import DataConfig, DatasetConfig, PreprocessConfig, load_data_config
from vidgen.data.download import DatasetDownloader


def test_load_data_config_builds_dataclasses(tmp_path: Path) -> None:
    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "repo_id": "MTEB/UCF101-51VA",
                    "raw_dir": "data/raw/ucf101_51va",
                    "allow_patterns": ["data/*.parquet"],
                },
                "preprocess": {
                    "output_dir": "data/processed/ucf101_51va",
                    "target_fps": 10.0,
                    "num_frames": 50,
                    "frame_width": 160,
                    "frame_height": 120,
                    "prefer_min_duration_s": 5.0,
                    "seed": 0,
                    "batch_size": 64,
                    "preview_clips": 8,
                    "save_clip_files": True,
                },
            }
        )
    )

    config = load_data_config(config_path)

    assert isinstance(config, DataConfig)
    assert config.dataset.repo_id == "MTEB/UCF101-51VA"
    assert config.dataset.allow_patterns == ("data/*.parquet",)
    assert config.preprocess.output_dir == Path("data/processed/ucf101_51va")
    assert config.preprocess.num_frames == 50
    assert config.preprocess.frame_width == 160
    assert config.preprocess.frame_height == 120
    assert config.preprocess.prefer_min_duration_s == 5.0
    assert config.preprocess.save_clip_files is True


def test_downloader_forwards_arguments(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path / "dataset")

    downloader = DatasetDownloader(
        repo_id="MTEB/UCF101-51VA",
        local_dir=tmp_path / "dataset",
        allow_patterns=("data/*.parquet",),
        download_fn=fake_download,
    )

    path = downloader.download()

    assert path == tmp_path / "dataset"
    assert calls == [
        {
            "dataset_id": "MTEB/UCF101-51VA",
            "local_dir": str(tmp_path / "dataset"),
            "allow_patterns": ["data/*.parquet"],
        }
    ]


def test_accepts_legacy_dataset_config() -> None:
    dataset = DatasetConfig(repo_id="a/b", raw_dir=Path("data/raw"))
    preprocess = PreprocessConfig(output_dir=Path("data/processed"))

    config = DataConfig(dataset=dataset, preprocess=preprocess)

    assert config.preprocess.target_fps == 10.0
    assert config.preprocess.frame_width == 160
    assert config.preprocess.frame_height == 120
    assert config.preprocess.prefer_min_duration_s == 5.0
    assert config.preprocess.save_clip_files is True


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump({"dataset": {"repo_id": "a/b"}}))

    with pytest.raises(ValueError, match="preprocess"):
        load_data_config(config_path)
