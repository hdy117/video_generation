"""任意 float/uint dtype 的增量 .npy memmap 写入器。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class MemmapArrayWriter:
    """顺序写入固定 shape 的 item，finalize 时压缩到实际写入数量。

    为什么不用 MemmapClipWriter：后者写死 uint8 clip；cache 需要存 fp16 latent
    / fp16 text embedding，所以这里泛化到任意 dtype。
    """

    _COPY_CHUNK = 64

    def __init__(
        self,
        path: Path,
        capacity: int,
        item_shape: tuple[int, ...],
        dtype: np.dtype | str,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self._path: Path = Path(path)
        self._capacity: int = int(capacity)
        self._item_shape: tuple[int, ...] = tuple(
            int(dim) for dim in item_shape
        )
        self._dtype: np.dtype = np.dtype(dtype)
        self._tmp_path: Path = self._path.with_name(f"{self._path.stem}.tmp.npy")
        self._array: np.memmap | None = None
        self._count: int = 0

    def open(self) -> "MemmapArrayWriter":
        """创建临时 memmap（容量 capacity），返回自身。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._tmp_path.exists():
            self._tmp_path.unlink()
        self._array = np.lib.format.open_memmap(
            self._tmp_path,
            mode="w+",
            dtype=self._dtype,
            shape=(self._capacity, *self._item_shape),
        )
        self._count = 0
        return self

    def append(self, item: np.ndarray) -> int:
        """追加一条 item，返回已写入数量；shape/dtype/容量不符时抛错。"""
        if self._array is None:
            raise RuntimeError("writer is not open")
        if tuple(item.shape) != self._item_shape:
            raise ValueError(
                f"item shape {tuple(item.shape)} != {self._item_shape}"
            )
        if item.dtype != self._dtype:
            raise ValueError(f"item dtype {item.dtype} != {self._dtype}")
        if self._count >= self._capacity:
            raise RuntimeError(f"writer capacity {self._capacity} exceeded")
        self._array[self._count] = item
        self._count += 1
        return self._count

    def finalize(self) -> int:
        """flush 并关闭 memmap；容量未写满时 compact 后原子替换目标文件。"""
        if self._array is None:
            raise RuntimeError("writer is not open")
        self._array.flush()
        del self._array
        self._array = None

        if self._count == self._capacity:
            os.replace(self._tmp_path, self._path)
            return self._count

        source: np.ndarray = np.load(self._tmp_path, mmap_mode="r")
        output: np.memmap = np.lib.format.open_memmap(
            self._path,
            mode="w+",
            dtype=self._dtype,
            shape=(self._count, *self._item_shape),
        )
        for start in range(0, self._count, self._COPY_CHUNK):
            stop = min(start + self._COPY_CHUNK, self._count)
            output[start:stop] = source[start:stop]
        output.flush()
        del output
        del source
        self._tmp_path.unlink()
        return self._count
