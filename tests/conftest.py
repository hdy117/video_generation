"""数据测试共用 fixture：内存合成 MP4 视频 bytes。"""

from __future__ import annotations

import io
from collections.abc import Callable

import av
import numpy as np
import pytest


def encode_video_bytes(frames: np.ndarray, fps: float = 25.0) -> bytes:
    """把 uint8 [T, H, W, 3] 帧编码为内存中的 MP4 bytes（mpeg4 编码）。"""
    buffer: io.BytesIO = io.BytesIO()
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
    """构造合成帧（像素值编码帧序号），返回 uint8 [T, H, W, 3]。"""
    frames: np.ndarray = np.zeros(
        (num_frames, height, width, 3), dtype=np.uint8
    )
    for index in range(num_frames):
        frames[index] = (index * 7) % 256
    return frames


@pytest.fixture
def video_bytes_factory() -> Callable[..., bytes]:
    """返回一个工厂函数：给定帧数/fps，生成合成 MP4 bytes。"""

    def factory(num_frames: int = 25, fps: float = 25.0) -> bytes:
        return encode_video_bytes(make_frames(num_frames), fps=fps)

    return factory
