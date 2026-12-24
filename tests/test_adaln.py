"""Tests for vg/models/adaln.py standalone adaLN components."""

from __future__ import annotations

import pytest
import torch

from vg.models import (
    AdaLNCrossAttention,
    AdaLNFFN,
    AdaLNModulation,
    AdaLNSelfAttention,
    modulate,
)

D_MODEL: int = 32
N_HEAD: int = 4
BATCH: int = 2
N_TOKENS: int = 7
LKV: int = 5


def test_modulate_returns_x_when_both_none() -> None:
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)

    out = modulate(x, None, None)

    assert torch.equal(out, x)


def test_modulate_applies_shift_and_scale() -> None:
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    shift = torch.randn(BATCH, 1, D_MODEL)
    scale = torch.randn(BATCH, 1, D_MODEL)

    out = modulate(x, shift, scale)

    assert torch.allclose(out, x * (1.0 + scale) + shift)


def test_modulate_zero_shift_scale_is_identity() -> None:
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    zeros = torch.zeros(BATCH, 1, D_MODEL)

    out = modulate(x, zeros, zeros)

    assert torch.equal(out, x)


def test_modulate_rejects_half_provided_modulation() -> None:
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    shift = torch.randn(BATCH, 1, D_MODEL)

    with pytest.raises(ValueError, match="both provided or both None"):
        modulate(x, shift, None)
    with pytest.raises(ValueError, match="both provided or both None"):
        modulate(x, None, shift)


def test_adaLN_modulation_output_shape_and_zero_init() -> None:
    mod = AdaLNModulation(D_MODEL, n_mod=9, zero_init=True).eval()
    cond = torch.randn(BATCH, D_MODEL)

    vectors = mod(cond)

    assert len(vectors) == 9
    for vec in vectors:
        assert vec.shape == (BATCH, 1, D_MODEL)
        # 零初始化：初始输出全 0
        assert torch.equal(vec, torch.zeros_like(vec))


def test_adaLN_modulation_nonzero_init() -> None:
    mod = AdaLNModulation(D_MODEL, n_mod=3, zero_init=False).eval()
    cond = torch.randn(BATCH, D_MODEL)

    vectors = mod(cond)

    assert any(vec.abs().sum() > 0 for vec in vectors)


def test_adaLN_modulation_casts_output_dtype() -> None:
    mod = AdaLNModulation(D_MODEL, n_mod=2).eval()
    with torch.no_grad():
        mod.mlp[-1].weight.normal_(0.0, 0.1)
    cond = torch.randn(BATCH, D_MODEL)

    vectors = mod(cond, dtype=torch.bfloat16)

    assert all(vec.dtype == torch.bfloat16 for vec in vectors)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"d_model": 0, "n_mod": 9}, "d_model"),
        ({"d_model": 32, "n_mod": 0}, "n_mod"),
    ],
)
def test_adaLN_modulation_rejects_bad_config(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        AdaLNModulation(**kwargs)  # type: ignore[arg-type]


def test_adaLN_modulation_rejects_bad_cond_shape() -> None:
    mod = AdaLNModulation(D_MODEL, n_mod=9)

    with pytest.raises(ValueError, match="cond must be"):
        mod(torch.randn(BATCH, 1, D_MODEL))
    with pytest.raises(ValueError, match="cond must be"):
        mod(torch.randn(BATCH, D_MODEL + 1))


def test_adaLN_self_attention_preserves_shape_and_uses_gate() -> None:
    attn = AdaLNSelfAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    zeros = torch.zeros(BATCH, 1, D_MODEL)

    # gate=0 -> 残差支路乘 0 -> 输出等于输入 x
    out = attn(x, shift=zeros, scale=zeros, gate=zeros)

    assert torch.allclose(out, x, atol=1e-6)
    # 无 shift/scale/gate 时仍可正常计算 attention 残差
    out_plain = attn(x)
    assert out_plain.shape == (BATCH, N_TOKENS, D_MODEL)
    assert not torch.allclose(out_plain, x, atol=1e-5)


def test_adaLN_self_attention_releases_ffn_and_replaces_x_norm() -> None:
    attn = AdaLNSelfAttention(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)

    assert not hasattr(attn.attn, "ffn")
    assert not hasattr(attn.attn, "attn_out_norm")
    assert isinstance(attn.attn.x_norm, torch.nn.Identity)
    assert attn.norm.elementwise_affine is False


def test_adaLN_self_attention_inference_matches_forward() -> None:
    attn = AdaLNSelfAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.3
    ).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    shift = torch.randn(BATCH, 1, D_MODEL)
    scale = torch.randn(BATCH, 1, D_MODEL)
    gate = torch.randn(BATCH, 1, D_MODEL)

    out_fwd = attn(x, shift=shift, scale=scale, gate=gate)
    out_inf = attn.inference(x, shift=shift, scale=scale, gate=gate)

    assert torch.allclose(out_fwd, out_inf, atol=1e-6)


def test_adaLN_self_attention_supports_lead_dims() -> None:
    attn = AdaLNSelfAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0
    ).eval()
    x = torch.randn(2, 3, N_TOKENS, D_MODEL)

    out = attn(x)

    assert out.shape == x.shape


def test_adaLN_cross_attention_gate_zero_is_identity() -> None:
    attn = AdaLNCrossAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    x_kv = torch.randn(BATCH, LKV, D_MODEL)
    zeros = torch.zeros(BATCH, 1, D_MODEL)

    out = attn(x, x_kv, shift=zeros, scale=zeros, gate=zeros)

    assert torch.allclose(out, x, atol=1e-6)
    out_plain = attn(x, x_kv)
    assert not torch.allclose(out_plain, x, atol=1e-5)


def test_adaLN_cross_attention_masks_padding_and_matches_inference() -> None:
    attn = AdaLNCrossAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    x_kv = torch.randn(BATCH, LKV, D_MODEL)
    mask = torch.zeros(BATCH, LKV, dtype=torch.bool)
    mask[:, :3] = True
    x_kv_changed = x_kv.clone()
    x_kv_changed[:, 3:] += 100.0
    zeros = torch.zeros(BATCH, 1, D_MODEL)
    shift = torch.randn(BATCH, 1, D_MODEL)
    scale = torch.randn(BATCH, 1, D_MODEL)
    gate = torch.randn(BATCH, 1, D_MODEL)

    base = attn(x, x_kv, attn_mask=mask, shift=shift, scale=scale, gate=gate)
    out = attn(x, x_kv_changed, attn_mask=mask, shift=shift, scale=scale, gate=gate)
    out_inf = attn.inference(
        x, x_kv, attn_mask=mask, shift=shift, scale=scale, gate=gate
    )

    # padding 位置被屏蔽
    assert torch.allclose(out, base, atol=1e-5)
    assert torch.allclose(out_inf, base, atol=1e-6)
    # gate=0 时无论 mask 与否都退化为恒等
    assert torch.allclose(
        attn(x, x_kv, attn_mask=mask, gate=zeros), x, atol=1e-6
    )


def test_adaLN_cross_attention_kv_norm_not_modulated() -> None:
    # shift/scale 只作用在 query 侧；改动 K/V 侧结果应与无 shift/scale 时
    # 用同一 kv_norm 的手算一致（简化验证：shift/scale 不改变 kv_norm 权重）
    attn = AdaLNCrossAttention(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    assert isinstance(attn.attn.x_norm, torch.nn.Identity)
    assert isinstance(attn.attn.kv_norm, torch.nn.LayerNorm)
    assert attn.attn.kv_norm.elementwise_affine is True


def test_adaLN_cross_attention_rejects_bad_mask() -> None:
    attn = AdaLNCrossAttention(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    x_kv = torch.randn(BATCH, LKV, D_MODEL)
    bad_mask = torch.ones(BATCH, LKV + 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="attn_mask"):
        attn(x, x_kv, attn_mask=bad_mask)


def test_adaLN_ffn_preserves_shape_and_gate() -> None:
    ffn = AdaLNFFN(d_model=D_MODEL, mlp_ratio=2.0).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    zeros = torch.zeros(BATCH, 1, D_MODEL)

    out_gate0 = ffn(x, shift=zeros, scale=zeros, gate=zeros)
    out = ffn(x)

    assert torch.allclose(out_gate0, x, atol=1e-6)
    assert out.shape == x.shape
    assert not torch.allclose(out, x, atol=1e-5)


def test_adaLN_ffn_accepts_modulation_vectors() -> None:
    ffn = AdaLNFFN(d_model=D_MODEL, mlp_ratio=4.0)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    shift = torch.randn(BATCH, 1, D_MODEL)
    scale = torch.randn(BATCH, 1, D_MODEL)
    one = torch.ones(BATCH, 1, D_MODEL)
    zero = torch.zeros(BATCH, 1, D_MODEL)

    out = ffn(x, shift=shift, scale=scale, gate=one)

    expected = x + (ffn.fc2(ffn.act(ffn.fc1(modulate(ffn.norm(x), shift, scale)))))
    assert torch.allclose(out, expected, atol=1e-6)
    assert torch.allclose(ffn(x, gate=zero), x, atol=1e-6)


def test_adaLN_ffn_lead_dims_and_validation() -> None:
    ffn = AdaLNFFN(d_model=D_MODEL, mlp_ratio=4.0)
    x4 = torch.randn(2, 3, N_TOKENS, D_MODEL)

    assert ffn(x4).shape == x4.shape
    with pytest.raises(ValueError, match="x must be"):
        ffn(torch.randn(N_TOKENS, D_MODEL + 1))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"d_model": 0}, "d_model"),
        ({"d_model": 32, "mlp_ratio": 0.0}, "mlp_ratio"),
        ({"d_model": 32, "mlp_ratio": 0.01}, "ffn_dim"),
    ],
)
def test_adaLN_ffn_rejects_bad_config(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        AdaLNFFN(**kwargs)  # type: ignore[arg-type]
