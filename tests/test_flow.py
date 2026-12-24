"""Tests for rectified flow (interpolation, velocity target, loss, timesteps)."""

from __future__ import annotations

import pytest
import torch

from vg.models.flow import RectifiedFlow


def test_interpolate_boundaries() -> None:
    flow = RectifiedFlow()
    x0 = torch.randn(2, 4)
    x1 = torch.randn(2, 4)

    assert torch.allclose(flow.interpolate(x0, x1, torch.zeros(2)), x0)
    assert torch.allclose(flow.interpolate(x0, x1, torch.ones(2)), x1)


def test_interpolate_midpoint_is_average() -> None:
    flow = RectifiedFlow()
    x0 = torch.zeros(3, 2, 5)
    x1 = torch.ones(3, 2, 5)

    out = flow.interpolate(x0, x1, torch.full((3,), 0.5))

    assert torch.allclose(out, torch.full_like(x0, 0.5))


def test_velocity_target_is_x1_minus_x0() -> None:
    flow = RectifiedFlow()
    x0 = torch.randn(2, 3)
    x1 = torch.randn(2, 3)

    assert torch.equal(flow.velocity(x0, x1), x1 - x0)


def test_loss_is_zero_for_identical_tensors() -> None:
    flow = RectifiedFlow()
    x = torch.randn(2, 3)

    assert float(flow.loss(x, x)) == 0.0


def test_loss_matches_mse() -> None:
    flow = RectifiedFlow()
    pred = torch.zeros(2, 3)
    target = torch.ones(2, 3)

    assert float(flow.loss(pred, target)) == pytest.approx(1.0)


def test_loss_rejects_shape_mismatch() -> None:
    flow = RectifiedFlow()

    with pytest.raises(ValueError, match="same shape"):
        flow.loss(torch.zeros(2, 3), torch.zeros(2, 4))


def test_interpolate_rejects_bad_shapes() -> None:
    flow = RectifiedFlow()

    with pytest.raises(ValueError, match="same shape"):
        flow.interpolate(torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2))
    with pytest.raises(ValueError, match="t must be"):
        flow.interpolate(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(3))


def test_velocity_rejects_shape_mismatch() -> None:
    flow = RectifiedFlow()

    with pytest.raises(ValueError, match="same shape"):
        flow.velocity(torch.zeros(2, 3), torch.zeros(2, 4))


def test_sample_timesteps_range_and_shape() -> None:
    flow = RectifiedFlow()
    generator = torch.Generator().manual_seed(0)

    t = flow.sample_timesteps(100, torch.device("cpu"), generator=generator)

    assert t.shape == (100,)
    assert t.dtype == torch.float32
    assert float(t.min()) >= 0.0
    assert float(t.max()) <= 1.0


def test_sample_timesteps_rejects_non_positive_batch() -> None:
    flow = RectifiedFlow()

    with pytest.raises(ValueError, match="batch_size"):
        flow.sample_timesteps(0, torch.device("cpu"))
