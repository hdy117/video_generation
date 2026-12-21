"""基于 PyAV 的内存视频解码 / MP4 编码（不落临时文件）。"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class DecodedVideo:
    """解码后的 RGB 视频。frames: uint8 [T, H, W, 3]，fps: 源帧率。"""

    frames: np.ndarray
    fps: float


@dataclass(frozen=True)
class VideoInfo:
    """不解码帧、只从容器元数据读出的信息。"""

    duration_s: float | None
    fps: float | None
    width: int
    height: int


class AvVideoReader:
    """直接解码内存中的视频 bytes（不写磁盘）。"""

    def read(self, data: bytes) -> DecodedVideo:
        """解码全部帧，输出 frames 为 uint8 [T, H, W, 3]。"""
        container = self._open(data)
        try:
            stream = self._video_stream(container)
            fps = self._stream_fps(stream)
            container_duration = container.duration
            frames = [
                frame.to_ndarray(format="rgb24") for frame in container.decode(stream)
            ]
        finally:
            container.close()

        if not frames:
            raise ValueError("no decodable frames in video")
        if fps is None and container_duration:
            fps = len(frames) / (container_duration / av.time_base)
        if fps is None or fps <= 0:
            raise ValueError("cannot determine video frame rate")
        return DecodedVideo(frames=np.stack(frames), fps=float(fps))

    def probe(self, data: bytes) -> VideoInfo:
        """从容器元数据读取时长、帧率和分辨率（不解码帧）。"""
        container: av.container.InputContainer = self._open(data)
        try:
            stream: av.video.stream.VideoStream = self._video_stream(container)
            duration: float | None = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            return VideoInfo(
                duration_s=duration,
                fps=self._stream_fps(stream),
                width=int(stream.codec_context.width),
                height=int(stream.codec_context.height),
            )
        finally:
            container.close()

    @staticmethod
    def _open(data: bytes) -> av.container.InputContainer:
        if not data:
            raise ValueError("empty video bytes")
        try:
            return av.open(io.BytesIO(data))
        except (av.error.FFmpegError, OSError) as exc:
            raise ValueError("could not open video bytes") from exc

    @staticmethod
    def _video_stream(
        container: av.container.InputContainer,
    ) -> av.video.stream.VideoStream:
        if not container.streams.video:
            raise ValueError("video bytes contain no video stream")
        return container.streams.video[0]

    @staticmethod
    def _stream_fps(stream: av.video.stream.VideoStream) -> float | None:
        rate = stream.average_rate or stream.guessed_rate
        return float(rate) if rate is not None else None


def write_mp4(
    path: Path,
    frames: np.ndarray,
    fps: float,
    codec: str = "libx264",
) -> None:
    """Write uint8 [T, H, W, 3] frames as an MP4 (yuv420p, no audio)."""
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError("frames must have shape [T, H, W, 3]")
    if frames.shape[0] == 0:
        raise ValueError("cannot write an empty video")
    if fps <= 0:
        raise ValueError("fps must be positive")
    height, width = frames.shape[1:3]
    if height % 2 or width % 2:
        raise ValueError("H.264/yuv420p requires even height and width")

    # libx264 不可用时回退到 mpeg4
    selected: str = codec if codec in av.codec.codecs_available else "mpeg4"
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="mp4") as container:
        stream: av.video.stream.VideoStream = container.add_stream(
            selected, rate=max(1, int(round(fps)))
        )
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        if selected == "libx264":
            stream.options = {"crf": "18", "preset": "veryfast"}
        else:
            stream.bit_rate = 2_000_000
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frame), format="rgb24"
            )
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
