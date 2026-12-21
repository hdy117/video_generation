"""Shared fixtures for data tests."""

from __future__ import annotations

import io

import av
import numpy as np
import pytest


def encode_video_bytes(frames: np.ndarray, fps: float = 25.0) -> bytes:
    """Encode uint8 [T, H, W, 3] frames to an in-memory MP4 (mpeg4)."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=int(fps))
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        for array in frames:
            video_frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def make_frames(num_frames: int, height: int = 48, width: int = 64) -> np.ndarray:
    """Synthetic frames whose pixel value encodes the frame index."""
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for index in range(num_frames):
        frames[index] = (index * 7) % 256
    return frames


@pytest.fixture
def video_bytes_factory():
    """Return a callable that encodes synthetic frames to MP4 bytes."""

    def factory(num_frames: int = 25, fps: float = 25.0) -> bytes:
        return encode_video_bytes(make_frames(num_frames), fps=fps)

    return factory
