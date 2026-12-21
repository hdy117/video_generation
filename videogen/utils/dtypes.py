"""Map config dtype names to torch dtypes."""

from __future__ import annotations

import torch

SUPPORTED_DTYPE_NAMES: tuple[str, ...] = ("float32", "float16", "bfloat16")
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a config dtype name to a torch.dtype; reject unknown names."""
    try:
        return _DTYPES[name]
    except KeyError as exc:
        raise ValueError(
            f"dtype must be one of float32/float16/bfloat16, got {name!r}"
        ) from exc
