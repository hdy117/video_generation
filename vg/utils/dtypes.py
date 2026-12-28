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


def resolve_autocast_dtype(precision: str) -> torch.dtype | None:
    """把训练/评估精度名转成 CUDA autocast dtype（fp32 关闭 autocast）。"""
    if precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(
        f"precision must be one of fp32/bf16/fp16, got {precision!r}"
    )
