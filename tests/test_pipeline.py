"""End-to-end tests on a tiny synthetic parquet dataset."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vg.config import DataConfig, DatasetConfig, PreprocessConfig
from vg.data.captions import CLASS_NAMES
from vg.factory import build_data_preprocessor


def write_split(
    raw_dir: Path,
    split: str,
    rows: list[tuple[bytes, str, int]],
) -> None:
    data_dir = raw_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field(
                "video",
                pa.struct(
                    [pa.field("bytes", pa.binary()), pa.field("path", pa.string())]
                ),
            ),
            pa.field("label", pa.int64()),
        ]
    )
    metadata = {
        b"huggingface": json.dumps(
            {
                "info": {
                    "features": {
                        "video": {"_type": "Video"},
                        "label": {"names": list(CLASS_NAMES)},
                    }
                }
            }
        ).encode()
    }
    table = pa.Table.from_pylist(
        [
            {"video": {"bytes": data, "path": source_id}, "label": label}
            for data, source_id, label in rows
        ],
        schema=schema.with_metadata(metadata),
    )
    pq.write_table(table, data_dir / f"{split}-00000-of-00001.parquet")


def make_config(tmp_path: Path) -> DataConfig:
    return DataConfig(
        dataset=DatasetConfig(repo_id="synthetic", raw_dir=tmp_path / "raw"),
        preprocess=PreprocessConfig(
            output_dir=tmp_path / "processed",
            batch_size=2,
            preview_clips=2,
            seed=0,
        ),
    )


def test_pipeline_keeps_resolution_and_discards_short_clips(
    tmp_path: Path, video_bytes_factory: Callable[..., bytes]
) -> None:
    long_clip = video_bytes_factory(num_frames=60, fps=10.0)  # 6 s
    short_clip = video_bytes_factory(num_frames=20, fps=10.0)  # 2 s
    write_split(
        tmp_path / "raw",
        "train",
        [
            (long_clip, "ApplyEyeMakeup/v_a.avi", 0),
            (long_clip, "ApplyLipstick/v_b.avi", 1),
            (short_clip, "Archery/v_c.avi", 2),
        ],
    )
    write_split(
        tmp_path / "raw",
        "test",
        [(long_clip, "Bowling/v_d.avi", 10)],
    )

    report = build_data_preprocessor(make_config(tmp_path)).run()

    output_dir = tmp_path / "processed"
    train = np.load(output_dir / "train.npy", mmap_mode="r")
    test = np.load(output_dir / "test.npy", mmap_mode="r")
    assert train.shape == (2, 50, 120, 160, 3)
    assert train.dtype == np.uint8
    assert test.shape == (1, 50, 120, 160, 3)
    assert np.load(output_dir / "train_labels.npy").tolist() == [0, 1]
    assert np.load(output_dir / "test_labels.npy").tolist() == [10]

    meta = json.loads((output_dir / "meta.json").read_text())
    assert meta["class_names"] == list(CLASS_NAMES)
    train_meta = meta["splits"]["train"]
    assert train_meta["num_scanned"] == 3
    assert train_meta["num_selected"] == 2
    assert train_meta["num_too_short"] == 1
    assert train_meta["num_written"] == 2
    assert train_meta["num_skipped_short"] == 0
    assert train_meta["resolution"] == {"height": 120, "width": 160}
    assert train_meta["source_resolution"] == {"height": 48, "width": 64}

    captions = json.loads((output_dir / "captions.json").read_text())
    assert captions["class_names"] == list(CLASS_NAMES)
    assert len(captions["prompts"]["PlayingCello"]) == 7

    train_clips = output_dir / "clips" / "train"
    clip_index = json.loads((train_clips / "index.json").read_text())
    assert clip_index["count"] == 2
    for entry in clip_index["clips"]:
        assert (train_clips / entry["npy"]).exists()
        assert (train_clips / entry["mp4"]).exists()
        assert (train_clips / entry["txt"]).exists()
        assert Path(entry["npy"]).stem == Path(entry["mp4"]).stem
        assert Path(entry["npy"]).stem == Path(entry["txt"]).stem
        assert len(entry["prompts"]) == 7
    assert meta["clip_files"]["counts"] == {"train": 2, "test": 1}
    assert report.clip_files == {"train": 2, "test": 1}

    assert (output_dir / "previews" / "train_grid.png").exists()
    assert (output_dir / "previews" / "duration_histogram.png").exists()
    assert report.splits["train"].num_written == 2
    assert report.splits["train"].num_too_short == 1


def test_pipeline_writes_empty_split_when_all_clips_are_short(
    tmp_path: Path, video_bytes_factory: Callable[..., bytes]
) -> None:
    short_clip = video_bytes_factory(num_frames=20, fps=10.0)
    long_clip = video_bytes_factory(num_frames=60, fps=10.0)
    write_split(
        tmp_path / "raw",
        "train",
        [
            (short_clip, "ApplyEyeMakeup/v_a.avi", 0),
            (short_clip, "ApplyLipstick/v_b.avi", 1),
        ],
    )
    write_split(
        tmp_path / "raw",
        "test",
        [(long_clip, "Bowling/v_d.avi", 10)],
    )

    report = build_data_preprocessor(make_config(tmp_path)).run()

    output_dir = tmp_path / "processed"
    train = np.load(output_dir / "train.npy", mmap_mode="r")
    assert train.shape == (0, 50, 120, 160, 3)
    assert np.load(output_dir / "train_labels.npy").shape == (0,)
    index = json.loads((output_dir / "clips" / "train" / "index.json").read_text())
    assert index["count"] == 0
    assert report.splits["train"].num_selected == 0
    assert report.splits["train"].num_too_short == 2
    assert not (output_dir / "previews" / "train_grid.png").exists()


def test_pipeline_records_decode_failures_and_skips_them(
    tmp_path: Path, video_bytes_factory: Callable[..., bytes]
) -> None:
    long_clip = video_bytes_factory(num_frames=60, fps=10.0)
    write_split(
        tmp_path / "raw",
        "train",
        [
            (long_clip, "ApplyEyeMakeup/v_a.avi", 0),
            (b"garbage", "ApplyLipstick/v_bad.avi", 1),
            (long_clip, "Archery/v_c.avi", 2),
        ],
    )
    write_split(
        tmp_path / "raw",
        "test",
        [(long_clip, "Bowling/v_d.avi", 10)],
    )

    report = build_data_preprocessor(make_config(tmp_path)).run()

    train = np.load(tmp_path / "processed" / "train.npy", mmap_mode="r")
    assert train.shape == (2, 50, 120, 160, 3)
    assert report.splits["train"].num_decode_failures == 1
    meta = json.loads((tmp_path / "processed" / "meta.json").read_text())
    assert len(meta["decode_failures"]) == 1
    assert meta["decode_failures"][0]["source_id"] == "ApplyLipstick/v_bad.avi"


def test_pipeline_rejects_mismatched_class_names(
    tmp_path: Path, video_bytes_factory: Callable[..., bytes]
) -> None:
    raw = tmp_path / "raw"
    write_split(
        raw,
        "train",
        [(video_bytes_factory(num_frames=60, fps=10.0), "a.avi", 0)],
    )
    write_split(
        raw,
        "test",
        [(video_bytes_factory(num_frames=60, fps=10.0), "b.avi", 0)],
    )
    test_file = raw / "data" / "test-00000-of-00001.parquet"
    table = pq.read_table(test_file)
    metadata = {
        b"huggingface": json.dumps(
            {
                "info": {
                    "features": {
                        "video": {"_type": "Video"},
                        "label": {"names": ["WrongClass"] * 51},
                    }
                }
            }
        ).encode()
    }
    pq.write_table(table.replace_schema_metadata(metadata), test_file)

    with pytest.raises(ValueError, match="class names"):
        build_data_preprocessor(make_config(tmp_path)).run()
