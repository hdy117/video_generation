"""Tests for Euler sampler and CFG."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vg.sampling import EulerSampler, apply_cfg


class _ConstantVelocityModel(torch.nn.Module):
    """返回固定 velocity（忽略输入），便于手算 Euler 积分。"""

    def __init__(self, velocity: float) -> None:
        super().__init__()
        self.velocity = velocity
        self.calls: int = 0

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls += 1
        return torch.full_like(x, self.velocity)


class _CondAwareModel(torch.nn.Module):
    """velocity = 文本 embedding 的第一个元素（用于验证 CFG 方向）。"""

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = text_embeds[:, 0, 0].view(-1, 1, 1, 1)
        return value.expand_as(x)


def test_apply_cfg_formula() -> None:
    cond = torch.tensor([2.0])
    uncond = torch.tensor([0.0])

    out = apply_cfg(cond, uncond, 4.0)

    assert torch.allclose(out, torch.tensor([8.0]))


def test_apply_cfg_scale_one_is_cond_and_zero_is_uncond() -> None:
    cond = torch.tensor([2.0])
    uncond = torch.tensor([1.0])

    assert torch.allclose(apply_cfg(cond, uncond, 1.0), cond)
    assert torch.allclose(apply_cfg(cond, uncond, 0.0), uncond)


def test_apply_cfg_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="same shape"):
        apply_cfg(torch.zeros(2), torch.zeros(3), 4.0)
    with pytest.raises(ValueError, match="guidance_scale"):
        apply_cfg(torch.zeros(2), torch.zeros(2), -1.0)


def test_euler_integrates_constant_velocity() -> None:
    model = _ConstantVelocityModel(velocity=3.0)
    sampler = EulerSampler(num_steps=5, guidance_scale=1.0)
    noise = torch.zeros(2, 4)

    out = sampler.sample(model, noise, torch.zeros(2, 3, 8))

    # x_1 = x_0 + sum(dt * v) = 0 + 1.0 * 3 = 3
    assert torch.allclose(out, torch.full_like(noise, 3.0), atol=1e-6)
    assert model.calls == 5


def test_euler_cfg_combines_cond_and_uncond() -> None:
    model = _CondAwareModel()
    sampler = EulerSampler(num_steps=2, guidance_scale=4.0)
    noise = torch.zeros(1, 2, 2, 2)
    cond = torch.ones(1, 1, 1)
    uncond = torch.zeros(1, 1, 1)

    out = sampler.sample(model, noise, cond, uncond_embeds=uncond)

    # v_cfg = 0 + 4*(1-0) = 4；积分 1 个单位 -> 4
    assert torch.allclose(out, torch.full_like(noise, 4.0), atol=1e-6)


def test_euler_cfg_requires_uncond_embeds() -> None:
    sampler = EulerSampler(num_steps=2, guidance_scale=4.0)

    with pytest.raises(ValueError, match="uncond_embeds"):
        sampler.sample(_ConstantVelocityModel(1.0), torch.zeros(1, 2), torch.zeros(1, 3, 8))


def test_euler_rejects_bad_init_and_noise() -> None:
    with pytest.raises(ValueError, match="num_steps"):
        EulerSampler(num_steps=0)
    with pytest.raises(ValueError, match="guidance_scale"):
        EulerSampler(num_steps=2, guidance_scale=-1.0)
    sampler = EulerSampler(num_steps=2, guidance_scale=1.0)
    with pytest.raises(ValueError, match="noise"):
        sampler.sample(_ConstantVelocityModel(1.0), torch.zeros(2), torch.zeros(1, 3, 8))


def _periodic_fixture(tmp_path: Path):
    """构造 PeriodicSampler 测试所需的最小 text cache 与依赖。"""
    import numpy as np

    from vg.data.text_cache import TextCache
    from vg.sampling.periodic import PeriodicSampler

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                in_channels=2, latent_frames=2, latent_height=2, latent_width=2
            )

        def forward(self, x, t, text_embeds, text_mask=None):
            return torch.zeros_like(x)

    class _FakeVae:
        def decode(self, latent: torch.Tensor) -> torch.Tensor:
            b, _, t = latent.shape[:3]
            return torch.zeros(b, 3, t, 4, 4)

    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "text_embeds.npy", np.zeros((5, 4, 8), dtype=np.float16))
    np.save(cache / "text_mask.npy", np.ones((5, 4), dtype=np.uint8))
    (cache / "text_index.json").write_text(
        '{"unconditional_row": 4, "class_rows": {"A": [0, 1], "B": [2, 3]}, '
        '"prompts": ["a", "b", "c", "d", ""]}'
    )
    return _TinyModel(), _FakeVae(), TextCache(cache), PeriodicSampler


def test_periodic_sampler_writes_videos(tmp_path: Path) -> None:
    model, fake_vae, text_cache, periodic_cls = _periodic_fixture(tmp_path)
    model.train()
    periodic = periodic_cls(
        model=model,
        sampler=EulerSampler(num_steps=2, guidance_scale=1.0),
        text_cache=text_cache,
        output_dir=tmp_path / "samples",
        vae=fake_vae,  # type: ignore[arg-type]
        class_indices=(0, 1),
        seed=0,
        device=torch.device("cpu"),
    )

    paths = periodic(10)

    assert len(paths) == 2
    assert all(p.is_file() for p in paths)
    assert (tmp_path / "samples" / "step_000010" / "meta.json").is_file()
    # 采样后恢复 train 模式
    assert model.training is True


def test_periodic_sampler_requires_vae_source(tmp_path: Path) -> None:
    model, _, text_cache, periodic_cls = _periodic_fixture(tmp_path)

    with pytest.raises(ValueError, match="vae"):
        periodic_cls(
            model=model,
            sampler=EulerSampler(num_steps=2, guidance_scale=1.0),
            text_cache=text_cache,
            output_dir=tmp_path,
        )
