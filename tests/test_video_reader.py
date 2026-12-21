"""Tests for the PyAV-based in-memory video reader."""

from __future__ import annotations

import numpy as np
import pytest

from vg.utils.video_io import AvVideoReader


def test_read_decodes_all_frames(video_bytes_factory: Callable[..., bytes]) -> None:
    data = video_bytes_factory(num_frames=25, fps=25.0)

    decoded = AvVideoReader().read(data)

    assert decoded.frames.shape == (25, 48, 64, 3)
    assert decoded.frames.dtype == np.uint8
    assert decoded.fps == pytest.approx(25.0)


def test_probe_reads_duration_fps_and_size(video_bytes_factory: Callable[..., bytes]) -> None:
    data = video_bytes_factory(num_frames=25, fps=25.0)

    info = AvVideoReader().probe(data)

    assert info.duration_s == pytest.approx(1.0, abs=0.05)
    assert info.fps == pytest.approx(25.0)
    assert info.width == 64
    assert info.height == 48


def test_read_rejects_empty_bytes() -> None:
    with pytest.raises(ValueError, match="empty"):
        AvVideoReader().read(b"")


def _audio_only_container() -> bytes:
    import io

    import av
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="wav") as container:
        stream = container.add_stream("pcm_s16le", rate=8000)
        stream.layout = "mono"
        frame = av.AudioFrame(format="s16", layout="mono", samples=800)
        frame.sample_rate = 8000
        frame.planes[0].update(np.zeros(800, dtype=np.int16).tobytes())
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_read_rejects_data_without_video_stream() -> None:
    with pytest.raises(ValueError, match="video stream"):
        AvVideoReader().read(_audio_only_container())


def test_read_rejects_garbage_bytes() -> None:
    with pytest.raises(ValueError, match="video"):
        AvVideoReader().read(b"not a video")
