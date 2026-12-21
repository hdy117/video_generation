"""Tests for per-clip .npy + .mp4 + .txt export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from videogen.data.captions import CLASS_NAMES, CaptionBank
from videogen.data.exporter import ClipFileExporter
from videogen.utils.video_io import AvVideoReader


def write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    clips = np.zeros((2, 50, 48, 64, 3), dtype=np.uint8)
    clips[0] = 40
    clips[1] = 180
    array_path = tmp_path / "train.npy"
    labels_path = tmp_path / "train_labels.npy"
    ids_path = tmp_path / "train_ids.json"
    np.save(array_path, clips)
    np.save(labels_path, np.asarray([0, 33], dtype=np.int64))
    ids_path.write_text(
        json.dumps(
            [
                {
                    "shard": "train-00000-of-00001.parquet",
                    "row_index": 0,
                    "source_id": "v_ApplyEyeMakeup_g01_c01.avi",
                    "label": 0,
                    "start_s": 1.2,
                },
                {
                    "shard": "train-00000-of-00001.parquet",
                    "row_index": 1,
                    "source_id": "v_PlayingCello_g01_c01.avi",
                    "label": 33,
                    "start_s": 0.0,
                },
            ]
        )
    )
    return array_path, labels_path, ids_path


def exporter() -> ClipFileExporter:
    return ClipFileExporter(target_fps=10.0, caption_bank=CaptionBank())


def test_exports_matching_npy_mp4_and_txt(tmp_path: Path) -> None:
    array_path, labels_path, ids_path = write_inputs(tmp_path)
    clips_root = tmp_path / "clips"

    count = exporter().export_split(
        split="train",
        array_path=array_path,
        labels_path=labels_path,
        ids_path=ids_path,
        class_names=CLASS_NAMES,
        clips_root=clips_root,
    )

    assert count == 2
    split_dir = clips_root / "train"
    index = json.loads((split_dir / "index.json").read_text())
    assert index["split"] == "train"
    assert index["count"] == 2

    for entry in index["clips"]:
        npy_path = split_dir / entry["npy"]
        mp4_path = split_dir / entry["mp4"]
        txt_path = split_dir / entry["txt"]
        assert npy_path.exists()
        assert mp4_path.exists()
        assert txt_path.exists()
        assert npy_path.stem == mp4_path.stem == txt_path.stem
        assert np.load(npy_path).shape == (50, 48, 64, 3)
        assert len(entry["prompts"]) == 7
        assert txt_path.read_text().splitlines() == entry["prompts"]

    first = index["clips"][0]
    assert first["class_name"] == "ApplyEyeMakeup"
    assert first["text"] == "a person applying eye makeup"
    assert first["source_id"] == "v_ApplyEyeMakeup_g01_c01.avi"
    decoded = AvVideoReader().read((split_dir / first["mp4"]).read_bytes())
    assert decoded.frames.shape == (50, 48, 64, 3)
    assert decoded.fps == 10.0


def test_rejects_mismatched_input_lengths(tmp_path: Path) -> None:
    array_path, labels_path, ids_path = write_inputs(tmp_path)
    np.save(labels_path, np.asarray([0], dtype=np.int64))

    with pytest.raises(ValueError, match="length"):
        exporter().export_split(
            split="train",
            array_path=array_path,
            labels_path=labels_path,
            ids_path=ids_path,
            class_names=CLASS_NAMES,
            clips_root=tmp_path / "clips",
        )
