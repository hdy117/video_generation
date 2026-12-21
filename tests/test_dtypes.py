"""Tests for config dtype-name resolution."""

from __future__ import annotations

import pytest
import torch

from videogen.utils.dtypes import resolve_dtype


def test_resolve_dtype_maps_names() -> None:
    assert resolve_dtype("float32") is torch.float32
    assert resolve_dtype("float16") is torch.float16
    assert resolve_dtype("bfloat16") is torch.bfloat16


def test_resolve_dtype_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="dtype"):
        resolve_dtype("int8")
