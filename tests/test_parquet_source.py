"""Tests for reading UCF101 parquet shards."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from videogen.data.parquet_source import ParquetVideoSource, discover_split_files


def write_parquet(
    path: Path,
    rows: list[tuple[bytes, str, int]],
    class_names: list[str] | None = None,
) -> None:
    class_names = class_names or ["ApplyEyeMakeup", "ApplyLipstick"]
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
                        "label": {"names": class_names},
                    }
                }
            }
        ).encode()
    }
    schema = schema.with_metadata(metadata)
    table = pa.Table.from_pylist(
        [
            {"video": {"bytes": data, "path": source_id}, "label": label}
            for data, source_id, label in rows
        ],
        schema=schema,
    )
    pq.write_table(table, path)


def test_iter_clips_yields_bytes_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "train-00000-of-00001.parquet"
    write_parquet(
        path,
        [(b"video-a", "ApplyEyeMakeup/v_a.avi", 0), (b"video-b", "ApplyLipstick/v_b.avi", 1)],
    )
    source = ParquetVideoSource(files=[path], split="train", batch_size=1)

    clips = list(source.iter_clips())

    assert len(clips) == 2
    assert clips[0].split == "train"
    assert clips[0].shard == path.name
    assert clips[0].row_index == 0
    assert clips[0].label == 0
    assert clips[0].source_id == "ApplyEyeMakeup/v_a.avi"
    assert clips[0].video_bytes == b"video-a"
    assert clips[1].row_index == 1


def test_iter_clips_resets_row_index_per_shard(tmp_path: Path) -> None:
    first = tmp_path / "train-00000-of-00002.parquet"
    second = tmp_path / "train-00001-of-00002.parquet"
    write_parquet(first, [(b"a", "a.avi", 0)])
    write_parquet(second, [(b"b", "b.avi", 0)])
    source = ParquetVideoSource(files=[first, second], split="train", batch_size=8)

    clips = list(source.iter_clips())

    assert [(clip.shard, clip.row_index) for clip in clips] == [
        (first.name, 0),
        (second.name, 0),
    ]


def test_label_names_are_read_from_schema_metadata(tmp_path: Path) -> None:
    path = tmp_path / "test-00000-of-00001.parquet"
    write_parquet(path, [(b"a", "a.avi", 0)], class_names=["Bowling", "Typing"])

    assert ParquetVideoSource.label_names(path) == ["Bowling", "Typing"]


def test_label_names_reject_missing_metadata(tmp_path: Path) -> None:
    path = tmp_path / "test.parquet"
    table = pa.Table.from_pylist([{"label": 0}])
    pq.write_table(table, path)

    with pytest.raises(ValueError, match="label names"):
        ParquetVideoSource.label_names(path)


def test_discover_split_files_groups_and_sorts(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in [
        "train-00001-of-00002.parquet",
        "train-00000-of-00002.parquet",
        "test-00000-of-00001.parquet",
    ]:
        (data_dir / name).write_bytes(b"")

    groups = discover_split_files(tmp_path)

    assert list(groups) == ["test", "train"]
    assert [p.name for p in groups["train"]] == [
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
    ]
