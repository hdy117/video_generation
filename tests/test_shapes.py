"""Shape contracts for DiTCustom: patchify / unpatchify / forward / boundaries."""

from __future__ import annotations

import pytest
import torch

from vg.config_types import ModelConfig
from vg.factory import build_model
from vg.models.dit_custom import DiTCustom, sinusoidal_timestep_embedding


def _small_config(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "in_channels": 2,
        "patch_size_t": 1,
        "patch_size_h": 1,
        "patch_size_w": 1,
        "dim": 32,
        "num_layers": 1,
        "num_heads": 2,
        "mlp_ratio": 2.0,
        "dropout": 0.0,
        "latent_frames": 2,
        "latent_height": 3,
        "latent_width": 4,
        "pad_to_patch_multiple": True,
        "text_dim": 512,
        "text_max_length": 4,
        "t_total": 25,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def _inputs(batch: int = 2, config: ModelConfig | None = None) -> tuple[torch.Tensor, ...]:
    cfg = config or _small_config()
    x = torch.randn(
        batch, cfg.in_channels, cfg.latent_frames, cfg.latent_height, cfg.latent_width
    )
    t = torch.randint(0, cfg.t_total, (batch,), dtype=torch.long)
    text = torch.randn(batch, cfg.text_max_length, 512)
    mask = torch.ones(batch, cfg.text_max_length, dtype=torch.bool)
    mask[:, 3:] = False
    return x, t, text, mask


def test_dit_custom_token_count_matches_config_contract() -> None:
    # [16, 13, 15, 20] + patch 1x2x2 -> H pad 15->16 -> 13*8*10 = 1,040 tokens
    cfg = ModelConfig()
    model = DiTCustom(
        d_model=cfg.dim,
        n_head=cfg.num_heads,
        n_layer=cfg.num_layers,
        patch_size=(1, 2, 2),
        latent_shape=(13, 15, 20),
    )

    assert model.grid_shape == (13, 8, 10)
    assert model.num_tokens == 1040
    assert model.patch_dim == 64


def test_dit_custom_forward_preserves_latent_shape() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    out = model(x, t, text, mask)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_custom_forward_without_mask() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, _ = _inputs(config=cfg)

    out = model(x, t, text)

    assert out.shape == x.shape


def test_dit_custom_forward_accepts_uint8_mask() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    out = model(x, t, text, mask.to(torch.uint8))

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_custom_patchify_unpatchify_roundtrip() -> None:
    cfg = _small_config(patch_size_h=2, patch_size_w=2, latent_height=5, latent_width=6)
    model = build_model(cfg).eval()
    x = torch.randn(2, cfg.in_channels, cfg.latent_frames, cfg.latent_height, cfg.latent_width)

    x_patch = model.patchify_fn(x)
    tokens = x_patch.view(2, model.d_model, model.num_tokens).transpose(-2, -1)
    # 用 head 投影回 patch_dim 再 unpatchify
    restored = model._unpatchify(model.head(tokens))

    assert tokens.shape == (2, model.num_tokens, model.d_model)
    assert restored.shape == (2, cfg.in_channels, 2, 6, 6)
    # 裁掉 H 的 pad 行后与原输入 shape 一致
    cropped = restored[:, :, :2, model.pad_h : model.pad_h + 5, :6]
    assert cropped.shape == x.shape


def test_dit_custom_rejects_wrong_latent_shape() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    with pytest.raises(ValueError, match="patchify produced"):
        model(x[:, :, :, :2, :], t, text, mask)


def test_dit_custom_rejects_bad_time_and_text_shapes() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    with pytest.raises(ValueError, match="T must be"):
        model(x, torch.zeros(3, dtype=torch.long), text, mask)
    # T 只接受 long/int（float 拒绝）
    with pytest.raises(ValueError, match="int/long"):
        model(x, torch.rand(2), text, mask)
    # T 越界拒绝
    with pytest.raises(ValueError, match="T index"):
        model(x, torch.tensor([0, cfg.t_total]), text, mask)
    with pytest.raises(ValueError, match="text must be"):
        model(x, t, text[:1], mask)
    with pytest.raises(ValueError, match="text must be"):
        model(x, t, torch.zeros(2, 4, 511), mask)


def test_sinusoidal_timestep_embedding_shape_and_bounds() -> None:
    t = torch.tensor([0.0, 0.5, 1.0])

    embed = sinusoidal_timestep_embedding(t, 8)

    assert embed.shape == (3, 8)
    assert torch.isfinite(embed).all()
    assert embed.abs().max() <= 1.0 + 1e-6
    # t=0 时 sin=0、cos=1
    assert torch.allclose(embed[0, :4], torch.zeros(4), atol=1e-6)
    assert torch.allclose(embed[0, 4:], torch.ones(4), atol=1e-6)
    with pytest.raises(ValueError, match="even"):
        sinusoidal_timestep_embedding(t, 7)
    with pytest.raises(ValueError, match="positive"):
        sinusoidal_timestep_embedding(t, 0)


def test_dit_custom_step_embedding_is_sinusoidal() -> None:
    """t token 来自 sinusoidal(T 缩放到 [0, 1000)) + Linear 投影，不同 T 产生不同 embedding。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    T = torch.tensor([0, 1], dtype=torch.long)
    t_scaled = T.float() * model.timestep_scale
    sin_embed = sinusoidal_timestep_embedding(t_scaled, model.d_model)
    projected = model.step_embedding_proj(sin_embed)

    assert projected.shape == (2, model.d_model)
    assert not torch.allclose(projected[0], projected[1])
    assert not hasattr(model, "step_embedding_fn")


def test_sinusoidal_timestep_scaling_covers_all_frequencies() -> None:
    """T 缩放到 [0, 1000) 后，低频通道也有足够分辨率（旧 T/T_total 时最低频几乎不变）。"""
    t_total = 25
    t_scaled = torch.arange(t_total, dtype=torch.float32) * (1000.0 / t_total)
    embed = sinusoidal_timestep_embedding(t_scaled, 64)
    sin_part = embed[:, :32]
    # 最高频通道经历多个周期
    assert sin_part[:, 0].abs().max() > 0.9
    # 最低频通道（第 31 列）在 T 上也有可见变化（旧比例下 std ~4e-5）
    assert sin_part[:, -1].std() > 1e-3


def test_dit_custom_final_adaln_depends_on_t() -> None:
    """final adaLN 用 t_embedding 调制输出头前特征：不同 T 的输出不同。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, _, text, mask = _inputs(config=cfg)
    # 让 final adaLN 非近零，放大差异
    torch.nn.init.normal_(model.final_adaln.md_proj[-1].weight, 0, 0.1)
    out0 = model(x, torch.zeros(2, dtype=torch.long), text, mask)
    out1 = model(x, torch.full((2,), cfg.t_total - 1, dtype=torch.long), text, mask)
    assert not torch.allclose(out0, out1)
    assert hasattr(model, "final_adaln")
    assert not hasattr(model, "final_norm")


def test_dit_custom_boundary_timesteps_produce_finite_output() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, _, text, mask = _inputs(config=cfg)

    out0 = model(x, torch.zeros(2, dtype=torch.long), text, mask)
    out1 = model(x, torch.full((2,), cfg.t_total - 1, dtype=torch.long), text, mask)

    assert torch.isfinite(out0).all() and torch.isfinite(out1).all()


def test_dit_custom_backward_finite_gradients() -> None:
    cfg = _small_config()
    model = build_model(cfg).train()
    x, t, text, mask = _inputs(config=cfg)
    x.requires_grad_(True)

    out = model(x, t, text, mask)
    out.sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None for p in model.parameters())


def test_dit_custom_patch1x1_no_downsample() -> None:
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
    assert model.num_tokens == 24
    assert model.patch_dim == 2  # in_channels 2 × patch 1×1×1
    assert model.pad_h == 0

    x = torch.randn(2, 2, 2, 3, 4)
    t = torch.tensor([0, 1], dtype=torch.long)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 4, dtype=torch.bool)
    out = model(x, t, text, mask)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_dit_custom_default_patch1x2x2_geometry_preserved() -> None:
    cfg = ModelConfig(dim=32, num_layers=1, num_heads=2, mlp_ratio=2.0)
    model = build_model(cfg, "dit_custom")

    assert model.grid_shape == (13, 8, 10)
    assert model.num_tokens == 1040
    assert model.patch_dim == 64
    assert model.pad_h == 1


def test_dit_custom_inference_matches_forward() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)

    out_fwd = model(x, t, text, mask)
    out_inf = model.inference(x, t, text, mask)

    assert out_inf.shape == out_fwd.shape
    assert torch.allclose(out_fwd, out_inf, atol=1e-6)


def test_dit_custom_adaln_zero_init_is_identity_block() -> None:
    """adaLN-Zero（near-zero init, std=1e-6）：block 初始近似恒等映射。"""
    cfg = _small_config()
    model = build_model(cfg).train()
    block = model.attn_blocks[0]
    torch.manual_seed(0)
    x = torch.randn(2, 6, model.d_model)
    cond = torch.randn(2, 5, model.d_model)
    c = torch.randn(2, 1, model.d_model)
    block.eval()
    with torch.no_grad():
        x_out, cond_out = block.forward(x, cond, c=c)
    # near-zero init（非精确 0）：初始输出与输入差异在 1e-4 以内
    assert torch.allclose(x_out, x, atol=1e-4)
    assert torch.allclose(cond_out, cond, atol=1e-4)


def test_dit_custom_float_mask_semantics_match_bool() -> None:
    """float mask（非零=保留）与 bool mask 语义一致（不会被 SDPA 当 additive）。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)
    mask_f = mask.float()
    out_bool = model(x, t, text, mask)
    out_float = model(x, t, text, mask_f)
    assert torch.allclose(out_bool, out_float, atol=1e-6)


def test_dit_custom_rejects_4d_block_input() -> None:
    """block 只接受 3D [B, N, d] 输入（4D 显式报错而不是静默算错）。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    block = model.attn_blocks[0]
    x4 = torch.randn(2, 3, 5, model.d_model)
    cond4 = torch.randn(2, 3, 4, model.d_model)
    with pytest.raises(ValueError, match="3D"):
        block.forward(x4, cond4, c=torch.randn(2, 1, model.d_model))


def test_dit_custom_rejects_odd_d_model_and_bad_heads() -> None:
    with pytest.raises(ValueError, match="even"):
        DiTCustom(d_model=33, n_head=3, n_layer=1, patch_size=(1, 1, 1), latent_shape=(2, 3, 4))
    with pytest.raises(ValueError, match="divisible"):
        DiTCustom(d_model=32, n_head=5, n_layer=1, patch_size=(1, 1, 1), latent_shape=(2, 3, 4))


def test_dit_custom_block_none_step_t_cond_uses_masked_mean() -> None:
    """step_t_cond=None 时用 cond 的有效 token 均值（忽略 padding token 内容）。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    block = model.attn_blocks[0]
    x = torch.randn(2, 5, model.d_model)
    cond = torch.randn(2, 4, model.d_model)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    cond2 = cond.clone()
    cond2[0, 3] = torch.randn_like(cond2[0, 3])  # 只改 padding token
    with torch.no_grad():
        out1, _ = block.forward(x, cond, c=None, cond_mask=mask)
        out2, _ = block.forward(x, cond2, c=None, cond_mask=mask)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_dit_custom_text_mask_blocks_padding_tokens() -> None:
    """text_mask=False 的 text token 不应影响输出。"""
    cfg = _small_config()
    model = build_model(cfg).eval()
    x, t, text, mask = _inputs(config=cfg)
    text2 = text.clone()
    text2[0, 3] = torch.randn_like(text2[0, 3])  # mask[0,3] = False
    out1 = model(x, t, text, mask)
    out2 = model(x, t, text2, mask)
    assert torch.allclose(out1[0], out2[0], atol=1e-5)


def test_dit_custom_latent_mask_isolates_padding() -> None:
    cfg = _small_config()
    model = build_model(cfg).eval()
    torch.manual_seed(0)
    x1 = torch.randn(2, 2, 2, 3, 4)
    x2 = x1.clone()
    x2[1, :, 1] = torch.randn_like(x2[1, :, 1])  # 只改 sample 1 的 padding 帧
    t = torch.tensor([3, 7], dtype=torch.long)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 4, dtype=torch.bool)
    latent_mask = torch.tensor([[True, True], [True, False]])

    out1 = model(x1, t, text, mask, latent_mask=latent_mask)
    out2 = model(x2, t, text, mask, latent_mask=latent_mask)

    # sample 1 的有效帧 0 不应受 padding 帧内容影响
    assert torch.allclose(out1[1, :, 0], out2[1, :, 0], atol=1e-5)
    with pytest.raises(ValueError, match="latent_mask"):
        model(x1, t, text, mask, latent_mask=torch.ones(2, 3, dtype=torch.bool))
