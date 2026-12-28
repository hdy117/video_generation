"""Shape contracts for DiT: patchify / unpatchify / forward / boundaries."""

from __future__ import annotations

import pytest
import torch

from vg.config_types import ModelConfig
from vg.models.dit import DiT, sinusoidal_timestep_embedding


def _small_config(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "in_channels": 16,
        "patch_size_t": 1,
        "patch_size_h": 2,
        "patch_size_w": 2,
        "dim": 32,
        "num_layers": 1,
        "num_heads": 2,
        "mlp_ratio": 2.0,
        "dropout": 0.0,
        "latent_frames": 4,
        "latent_height": 5,
        "latent_width": 6,
        "pad_to_patch_multiple": True,
        "text_dim": 16,
        "text_max_length": 8,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def _inputs(batch: int = 2, config: ModelConfig | None = None) -> tuple[torch.Tensor, ...]:
    cfg = config or _small_config()
    x = torch.randn(
        batch, cfg.in_channels, cfg.latent_frames, cfg.latent_height, cfg.latent_width
    )
    t = torch.rand(batch)
    text = torch.randn(batch, cfg.text_max_length, cfg.text_dim)
    mask = torch.ones(batch, cfg.text_max_length, dtype=torch.bool)
    mask[:, 5:] = False
    return x, t, text, mask


def test_dit_token_count_matches_config_contract() -> None:
    # [16, 13, 15, 20] + patch 1x2x2 -> H pad 15->16 -> 13*8*10 = 1,040 tokens
    cfg = ModelConfig()
    model = DiT(cfg)

    assert model.grid_shape == (13, 8, 10)
    assert model.num_tokens == 1040
    assert model.patch_dim == 64


def test_dit_forward_preserves_latent_shape() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    out = model(x, t, text, mask)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_forward_without_mask() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, t, text, _ = _inputs(config=cfg)

    out = model(x, t, text)

    assert out.shape == x.shape


def test_dit_forward_accepts_uint8_mask() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    out = model(x, t, text, mask.to(torch.uint8))

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_patchify_unpatchify_roundtrip() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x = torch.randn(2, cfg.in_channels, cfg.latent_frames, cfg.latent_height, cfg.latent_width)

    padded = model._pad_input(x)
    tokens = model._patchify(padded)
    restored = model._unpatchify(tokens)

    assert tokens.shape == (2, model.num_tokens, model.patch_dim)
    assert restored.shape == (2, cfg.in_channels, 4, 6, 6)
    # 裁掉 pad 后与原始输入完全一致
    assert torch.equal(restored[:, :, :4, :5, :6], x)


def test_dit_rejects_wrong_latent_shape() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    with pytest.raises(ValueError, match="x must be"):
        model(x[:, :, :, :3, :], t, text, mask)


def test_dit_rejects_bad_time_and_text_shapes() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    with pytest.raises(ValueError, match="t must be"):
        model(x, torch.zeros(3), text, mask)
    with pytest.raises(ValueError, match="text_embeds must be"):
        model(x, t, text[:1], mask)
    with pytest.raises(ValueError, match="text_dim"):
        model(x, t, torch.zeros(2, 8, cfg.text_dim + 1), mask)


def test_model_config_rejects_non_divisible_without_padding() -> None:
    # pad_to_patch_multiple=False 时 ModelConfig 本身会校验整除性
    with pytest.raises(ValueError, match="divisible"):
        _small_config(pad_to_patch_multiple=False)


def test_dit_boundary_timesteps_produce_finite_output() -> None:
    cfg = _small_config()
    model = DiT(cfg).eval()
    x, _, text, mask = _inputs(config=cfg)

    out0 = model(x, torch.zeros(2), text, mask)
    out1 = model(x, torch.ones(2), text, mask)

    assert torch.isfinite(out0).all() and torch.isfinite(out1).all()


def test_dit_backward_finite_gradients() -> None:
    cfg = _small_config()
    model = DiT(cfg).train()
    x, t, text, mask = _inputs(config=cfg)
    x.requires_grad_(True)

    out = model(x, t, text, mask)
    out.sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None for p in model.parameters())


def test_sinusoidal_timestep_embedding_shape_and_bounds() -> None:
    t = torch.tensor([0.0, 0.5, 1.0])

    embed = sinusoidal_timestep_embedding(t, 8)

    assert embed.shape == (3, 8)
    assert torch.isfinite(embed).all()
    assert embed.abs().max() <= 1.0 + 1e-6
    with pytest.raises(ValueError, match="even"):
        sinusoidal_timestep_embedding(t, 7)


def test_dit_custom_patch1x1_no_downsample() -> None:
    from vg.factory import build_model

    cfg = _small_config(
        in_channels=2,
        patch_size_h=1,
        patch_size_w=1,
        dim=32,
        latent_frames=2,
        latent_height=3,
        latent_width=4,
        text_dim=512,
        text_max_length=4,
        mlp_ratio=2.0,
    )
    model = build_model(cfg, "dit_custom").eval()

    assert model.grid_shape == (2, 3, 4)
    assert model.n_tokens == 24
    assert model.patch_dim == 2  # in_channels 2 × patch 1×1×1
    assert model.pad_h == 0

    x = torch.randn(2, 2, 2, 3, 4)
    t = torch.rand(2)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 4, dtype=torch.bool)
    out = model(x, t, text, mask)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_custom_default_patch1x2x2_geometry_preserved() -> None:
    from vg.factory import build_model

    cfg = ModelConfig(dim=32, num_layers=1, num_heads=2, mlp_ratio=2.0)
    model = build_model(cfg, "dit_custom")

    assert model.grid_shape == (13, 8, 10)
    assert model.n_tokens == 1040
    assert model.patch_dim == 64
    assert model.pad_h == 1


def test_dit_custom_latent_mask_isolates_padding() -> None:
    from vg.factory import build_model

    cfg = _small_config(
        in_channels=2,
        patch_size_h=1,
        patch_size_w=1,
        dim=32,
        latent_frames=2,
        latent_height=3,
        latent_width=4,
        text_dim=512,
        text_max_length=4,
        mlp_ratio=2.0,
    )
    model = build_model(cfg, "dit_custom").eval()
    torch.manual_seed(0)
    x1 = torch.randn(2, 2, 2, 3, 4)
    x2 = x1.clone()
    x2[1, :, 1] = torch.randn_like(x2[1, :, 1])  # 只改 sample 1 的 padding 帧
    t = torch.rand(2)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 4, dtype=torch.bool)
    latent_mask = torch.tensor([[True, True], [True, False]])

    out1 = model(x1, t, text, mask, latent_mask=latent_mask)
    out2 = model(x2, t, text, mask, latent_mask=latent_mask)

    # sample 1 的有效帧 0 不应受 padding 帧内容影响
    assert torch.allclose(out1[1, :, 0], out2[1, :, 0], atol=1e-5)
    with pytest.raises(ValueError, match="latent_mask"):
        model(x1, t, text, mask, latent_mask=torch.ones(2, 3, dtype=torch.bool))
