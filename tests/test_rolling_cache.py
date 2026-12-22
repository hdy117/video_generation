"""Tests for the preallocated ring-buffer KV cache with arbitrary lead dims."""

from __future__ import annotations

import pytest
import torch

from vg.models import RollingKVCache

H: int = 3
D: int = 5
CAP: int = 4


def _make_cache(
    lead_dims: tuple[int, ...] = (2,),
    capacity: int = CAP,
    dtype: torch.dtype = torch.float32,
) -> RollingKVCache:
    return RollingKVCache(
        n_head=H,
        head_dim=D,
        capacity=capacity,
        lead_dims=lead_dims,
        dtype=dtype,
    )


def _chunk(
    step: int,
    lead_dims: tuple[int, ...] = (2,),
    n_tokens: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic (k, v) pair tagged with `step` for order assertions."""
    k: torch.Tensor = torch.full((*lead_dims, H, n_tokens, D), float(step))
    v: torch.Tensor = torch.full((*lead_dims, H, n_tokens, D), float(step + 100))
    return k, v


def test_buffers_are_preallocated_with_fixed_shape() -> None:
    cache: RollingKVCache = _make_cache()

    assert cache.k.shape == (2, H, CAP, D)
    assert cache.v.shape == (2, H, CAP, D)
    assert cache.capacity == CAP
    assert cache.length == 0


def test_supports_no_lead_dims() -> None:
    cache: RollingKVCache = _make_cache(lead_dims=())

    assert cache.k.shape == (H, CAP, D)
    cache.append(*_chunk(0, lead_dims=()))
    k, _ = cache.get()

    assert k.shape == (H, 1, D)


def test_supports_multiple_lead_dims() -> None:
    cache: RollingKVCache = _make_cache(lead_dims=(2, 3))

    assert cache.k.shape == (2, 3, H, CAP, D)
    cache.append(*_chunk(0, lead_dims=(2, 3)))
    k, _ = cache.get()

    assert k.shape == (2, 3, H, 1, D)


def test_buffers_are_registered_non_persistent() -> None:
    cache: RollingKVCache = _make_cache()
    names: set[str] = set(cache.state_dict().keys())

    assert "k" not in names
    assert "v" not in names


def test_empty_get_returns_zero_length() -> None:
    cache: RollingKVCache = _make_cache()

    k, v = cache.get()

    assert k.shape == (2, H, 0, D)
    assert v.shape == (2, H, 0, D)


def test_append_and_get_preserve_chronological_order() -> None:
    cache: RollingKVCache = _make_cache()

    for step in range(3):
        cache.append(*_chunk(step))

    k, v = cache.get()

    assert cache.length == 3
    assert k.shape == (2, H, 3, D)
    expected: torch.Tensor = torch.tensor([[0.0, 1.0, 2.0]]).expand(2, H, 3)
    assert torch.equal(k[:, :, :, 0], expected)
    assert v[:, 0, :, 0].tolist() == [[100.0, 101.0, 102.0]] * 2


def test_append_multiple_tokens_at_once() -> None:
    cache: RollingKVCache = _make_cache()
    k: torch.Tensor = torch.arange(2 * H * 2 * D, dtype=torch.float32).view(
        2, H, 2, D
    )

    cache.append(k, k)
    out_k, _ = cache.get()

    assert cache.length == 2
    assert torch.equal(out_k, k)


def test_wrap_around_keeps_last_capacity_tokens_in_order() -> None:
    cache: RollingKVCache = _make_cache(capacity=3)

    for step in range(5):
        cache.append(*_chunk(step))

    k, v = cache.get()

    assert cache.length == 3
    # 最旧 -> 最新：2, 3, 4
    assert k[0, 0, :, 0].tolist() == [2.0, 3.0, 4.0]
    assert v[0, 0, :, 0].tolist() == [102.0, 103.0, 104.0]


def test_wrap_around_matches_cat_reference() -> None:
    cache: RollingKVCache = _make_cache(capacity=CAP)
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for step in range(7):
        k, v = _chunk(step, n_tokens=2)
        cache.append(k, v)
        ks.append(k)
        vs.append(v)

    k, v = cache.get()

    # 每个 step 的 chunk 有 2 个 token，拼接后只保留最后 CAP 个 token
    all_k: torch.Tensor = torch.cat(ks, dim=2)[:, :, -CAP:]
    all_v: torch.Tensor = torch.cat(vs, dim=2)[:, :, -CAP:]
    assert torch.equal(k, all_k)
    assert torch.equal(v, all_v)


def test_wrap_around_with_extra_lead_dims() -> None:
    cache: RollingKVCache = _make_cache(lead_dims=(2, 3), capacity=3)
    ks: list[torch.Tensor] = []
    for step in range(5):
        k, v = _chunk(step, lead_dims=(2, 3), n_tokens=2)
        cache.append(k, v)
        ks.append(k)

    k, _ = cache.get()

    all_k: torch.Tensor = torch.cat(ks, dim=-2)[..., -3:, :]
    assert torch.equal(k, all_k)


def test_append_chunk_larger_than_capacity_keeps_last_tokens() -> None:
    cache: RollingKVCache = _make_cache(capacity=3)
    k: torch.Tensor = torch.arange(2 * H * 5 * D, dtype=torch.float32).view(
        2, H, 5, D
    )

    cache.append(k, k)
    out_k, _ = cache.get()

    assert cache.length == 3
    assert torch.equal(out_k, k[:, :, -3:])


def test_reset_clears_length_and_pointer() -> None:
    cache: RollingKVCache = _make_cache(capacity=2)
    cache.append(*_chunk(0))
    cache.append(*_chunk(1))
    cache.append(*_chunk(2))

    cache.reset()
    k, _ = cache.get()

    assert cache.length == 0
    assert k.shape == (2, H, 0, D)
    cache.append(*_chunk(9))
    out_k, _ = cache.get()
    assert out_k[0, 0, :, 0].tolist() == [9.0]


def test_append_rejects_wrong_shape() -> None:
    cache: RollingKVCache = _make_cache()

    with pytest.raises(ValueError, match="shape"):
        cache.append(
            torch.zeros(2, H, 1, D + 1), torch.zeros(2, H, 1, D + 1)
        )


def test_append_rejects_wrong_lead_dims() -> None:
    cache: RollingKVCache = _make_cache()

    with pytest.raises(ValueError, match="shape"):
        cache.append(
            torch.zeros(3, H, 1, D), torch.zeros(3, H, 1, D)
        )


def test_append_rejects_wrong_dtype() -> None:
    cache: RollingKVCache = _make_cache(dtype=torch.float16)

    with pytest.raises(ValueError, match="dtype"):
        cache.append(
            torch.zeros(2, H, 1, D, dtype=torch.float32),
            torch.zeros(2, H, 1, D, dtype=torch.float32),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_head=0, head_dim=D, capacity=CAP),
        dict(n_head=H, head_dim=0, capacity=CAP),
        dict(n_head=H, head_dim=D, capacity=0),
        dict(n_head=H, head_dim=D, capacity=CAP, lead_dims=(0,)),
        dict(n_head=H, head_dim=D, capacity=CAP, lead_dims=(2, -1)),
    ],
)
def test_rejects_non_positive_dimensions(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="positive"):
        RollingKVCache(**kwargs)


def test_append_zero_tokens_is_noop() -> None:
    cache: RollingKVCache = _make_cache()
    cache.append(*_chunk(0))

    cache.append(
        torch.zeros(2, H, 0, D), torch.zeros(2, H, 0, D)
    )

    assert cache.length == 1
    k, _ = cache.get()
    assert k.shape == (2, H, 1, D)
