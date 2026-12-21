"""把配置中的 dtype 名称映射到 torch.dtype。"""

from __future__ import annotations

import torch

# 配置里允许的 dtype 名称
SUPPORTED_DTYPE_NAMES: tuple[str, ...] = ("float32", "float16", "bfloat16")
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)

# 名称 -> torch.dtype 查表
_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    """把配置 dtype 名称转成 torch.dtype；未知名称抛 ValueError。"""
    try:
        return _DTYPES[name]
    except KeyError as exc:
        raise ValueError(
            f"dtype must be one of float32/float16/bfloat16, got {name!r}"
        ) from exc
