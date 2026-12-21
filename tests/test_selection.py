"""Tests for strict duration filtering: short clips are discarded, never padded."""

from __future__ import annotations

import pytest

from videogen.data.selection import ClipProbe, DurationSelector


def probe(duration_s: float, split: str = "train", row: int = 0) -> ClipProbe:
    return ClipProbe(
        split=split,
        shard=f"{split}-00000-of-00001.parquet",
        row_index=row,
        label=0,
        source_id=f"clip_{row}.avi",
        duration_s=duration_s,
        height=240,
        width=320,
    )


def test_selects_only_clips_at_least_five_seconds() -> None:
    probes = [probe(d, row=i) for i, d in enumerate([6.0, 7.0, 5.0, 4.9, 3.0])]
    selector = DurationSelector(min_duration_s=5.0)

    selection = selector.select(probes)["train"]

    assert [c.duration_s for c in selection.clips] == [6.0, 7.0, 5.0]
    assert selection.num_scanned == 5
    assert selection.num_too_short == 2


def test_short_clips_are_discarded_without_padding() -> None:
    probes = [probe(4.9, row=0), probe(3.0, row=1)]
    selector = DurationSelector(min_duration_s=5.0)

    selection = selector.select(probes)["train"]

    assert selection.clips == ()
    assert selection.num_scanned == 2
    assert selection.num_too_short == 2


def test_exactly_five_seconds_counts_as_long_enough() -> None:
    selection = DurationSelector(min_duration_s=5.0).select([probe(5.0)])["train"]

    assert len(selection.clips) == 1
    assert selection.num_too_short == 0


def test_selection_is_independent_per_split() -> None:
    probes = [
        probe(6.0, split="train", row=0),
        probe(4.0, split="train", row=1),
        probe(6.0, split="test", row=0),
        probe(5.5, split="test", row=1),
    ]

    selections = DurationSelector(min_duration_s=5.0).select(probes)

    assert len(selections["train"].clips) == 1
    assert selections["train"].num_too_short == 1
    assert len(selections["test"].clips) == 2
    assert selections["test"].num_too_short == 0


def test_rejects_negative_duration() -> None:
    with pytest.raises(ValueError, match="duration_s"):
        probe(-1.0)
