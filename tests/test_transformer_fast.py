"""Tests for SelfAttentionFast / CrossAttentionFast (shape, causal, GQA, validation)."""

from __future__ import annotations

import pytest
import torch

from vg.models import CrossAttentionFast, SelfAttentionFast
from vg.models.transformer_fast import AttentionBase

D_MODEL: int = 32
N_HEAD: int = 4


def test_self_attention_preserves_shape() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 7, D_MODEL)

    out: torch.Tensor = module(x)

    assert out.shape == (2, 7, D_MODEL)


def test_self_attention_supports_arbitrary_lead_dims() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)

    out: torch.Tensor = module(x)

    assert out.shape == (2, 3, 5, D_MODEL)


def test_cross_attention_allows_kv_length_different_from_query() -> None:
    module = CrossAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)

    out: torch.Tensor = module(x, x_kv)

    assert out.shape == (2, 5, D_MODEL)


def test_per_head_scale_is_inverse_sqrt_head_dim() -> None:
    module = SelfAttentionFast(d_model=64, n_head=8)

    # d_h = 64 / 8 = 8 -> scale = 1 / sqrt(8)
    assert module.scale_value == pytest.approx(8**-0.5)


@pytest.mark.parametrize("n_head,n_kv_head", [(4, 4), (4, 2), (8, 1)])
def test_gqa_head_configurations_produce_expected_shape(
    n_head: int, n_kv_head: int
) -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=n_head, n_kv_head=n_kv_head)
    x: torch.Tensor = torch.randn(2, 6, D_MODEL)

    out: torch.Tensor = module(x)

    assert out.shape == (2, 6, D_MODEL)


def test_self_attention_causal_mask_blocks_future_tokens() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, is_causal=True
    ).eval()
    x: torch.Tensor = torch.randn(1, 5, D_MODEL)
    baseline: torch.Tensor = module(x)
    x_changed: torch.Tensor = x.clone()
    x_changed[:, -1] += 10.0

    out: torch.Tensor = module(x_changed)

    # 最后一个 token 变化不应影响前面位置（因果 mask）
    assert torch.allclose(out[:, :4], baseline[:, :4], atol=1e-4)


def test_cross_attention_forces_non_causal() -> None:
    # CrossAttentionFast 不接受 is_causal 参数（总是 False）
    with pytest.raises(TypeError):
        CrossAttentionFast(d_model=D_MODEL, n_head=N_HEAD, is_causal=True)  # type: ignore[call-arg]


def test_dropout_disabled_in_eval_mode() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.9
    ).eval()
    x: torch.Tensor = torch.randn(2, 7, D_MODEL)

    out_a: torch.Tensor = module(x)
    out_b: torch.Tensor = module(x)

    assert torch.equal(out_a, out_b)


def test_dropout_active_in_train_mode() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.5
    ).train()
    x: torch.Tensor = torch.randn(2, 7, D_MODEL)

    out_a: torch.Tensor = module(x)
    out_b: torch.Tensor = module(x)

    assert not torch.equal(out_a, out_b)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_rejects_dropout_out_of_range(bad: float) -> None:
    with pytest.raises(ValueError, match="drop_out"):
        SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=bad)


@pytest.mark.parametrize("bad", [0, -4])
def test_rejects_non_positive_n_head(bad: int) -> None:
    with pytest.raises(ValueError, match="n_head"):
        SelfAttentionFast(d_model=D_MODEL, n_head=bad)


@pytest.mark.parametrize("n_kv", [3, 8])
def test_rejects_n_kv_head_not_dividing_n_head(n_kv: int) -> None:
    with pytest.raises(ValueError, match="divisible"):
        SelfAttentionFast(d_model=D_MODEL, n_head=4, n_kv_head=n_kv)


def test_rejects_d_model_not_divisible_by_n_head() -> None:
    with pytest.raises(ValueError, match="d_model"):
        SelfAttentionFast(d_model=30, n_head=4, n_kv_head=4)


def test_rejects_non_positive_d_model() -> None:
    with pytest.raises(ValueError, match="d_model"):
        SelfAttentionFast(d_model=0, n_head=1)


def test_rejects_negative_max_kv_cache() -> None:
    with pytest.raises(ValueError, match="max_kv_cache"):
        SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, max_kv_cache=-1)


def test_rejects_input_with_wrong_last_dim() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)

    with pytest.raises(ValueError, match="ending dimension"):
        module(torch.randn(2, 5, D_MODEL + 1))


def test_rejects_input_with_rank_below_3() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)

    with pytest.raises(ValueError, match="3-dimensional"):
        module(torch.randn(5, D_MODEL))


def test_backward_produces_finite_gradients() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2)
    x: torch.Tensor = torch.randn(2, 5, D_MODEL, requires_grad=True)

    out: torch.Tensor = module(x)
    out.sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_attention_base_is_exported() -> None:
    assert issubclass(SelfAttentionFast, AttentionBase)
    assert issubclass(CrossAttentionFast, AttentionBase)


def test_cross_attention_masks_padded_kv_tokens() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    # True = keep, False = mask out; 只保留前 4 个 token
    mask: torch.Tensor = torch.zeros(2, 1, 1, 9, dtype=torch.bool)
    mask[:, :, :, :4] = True

    baseline: torch.Tensor = module(x, x_kv, attn_mask=mask)
    x_kv_changed: torch.Tensor = x_kv.clone()
    x_kv_changed[:, 4:] += 100.0
    out: torch.Tensor = module(x, x_kv_changed, attn_mask=mask)

    # padding 位置（4..8）被屏蔽：改动它们不影响输出
    assert torch.allclose(out, baseline, atol=1e-5)


def test_cross_attention_mask_is_optional_and_backward_compatible() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)

    out_default: torch.Tensor = module(x, x_kv)
    out_none: torch.Tensor = module(x, x_kv, attn_mask=None)

    assert torch.equal(out_default, out_none)


def test_cross_attention_accepts_2d_bool_mask() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_4d: torch.Tensor = torch.zeros(2, 1, 1, 9, dtype=torch.bool)
    mask_4d[:, :, :, :4] = True
    mask_2d: torch.Tensor = mask_4d.squeeze(1).squeeze(1)

    out_4d: torch.Tensor = module(x, x_kv, attn_mask=mask_4d)
    out_2d: torch.Tensor = module(x, x_kv, attn_mask=mask_2d)

    assert torch.allclose(out_4d, out_2d, atol=1e-5)


def test_cross_attention_rejects_mask_with_wrong_kv_length() -> None:
    module = CrossAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    bad_mask: torch.Tensor = torch.ones(2, 1, 1, 8, dtype=torch.bool)

    with pytest.raises(ValueError, match="attn_mask"):
        module(x, x_kv, attn_mask=bad_mask)


def test_cross_attention_accepts_uint8_mask_like_text_cache() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    # text_mask.npy 的 dtype 是 uint8（1 = 有效 token，0 = padding）
    mask_u8: torch.Tensor = torch.zeros(2, 1, 1, 9, dtype=torch.uint8)
    mask_u8[:, :, :, :4] = 1
    mask_bool: torch.Tensor = mask_u8.bool()

    out_u8: torch.Tensor = module(x, x_kv, attn_mask=mask_u8)
    out_bool: torch.Tensor = module(x, x_kv, attn_mask=mask_bool)

    assert torch.allclose(out_u8, out_bool, atol=1e-6)


def test_cross_attention_uint8_mask_actually_masks_padding() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_u8: torch.Tensor = torch.zeros(2, 9, dtype=torch.uint8)
    mask_u8[:, :4] = 1

    baseline: torch.Tensor = module(x, x_kv, attn_mask=mask_u8)
    x_kv_changed: torch.Tensor = x_kv.clone()
    x_kv_changed[:, 4:] += 100.0
    out: torch.Tensor = module(x, x_kv_changed, attn_mask=mask_u8)

    assert torch.allclose(out, baseline, atol=1e-5)


def test_prepare_attn_mask_moves_mask_to_query_device() -> None:
    # 用 meta device 模拟「mask 与 query 不同设备」，不需要真实 GPU
    x_meta: torch.Tensor = torch.empty(2, 5, D_MODEL, device="meta")
    mask_cpu: torch.Tensor = torch.ones(2, 1, 1, 9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask_cpu, x_meta, 9
    )

    assert prepared.device == x_meta.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cross_attention_accepts_cpu_mask_on_cuda_model() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).cuda().eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL, device="cuda")
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL, device="cuda")
    mask_cpu: torch.Tensor = torch.zeros(2, 9, dtype=torch.uint8)
    mask_cpu[:, :4] = 1

    out: torch.Tensor = module(x, x_kv, attn_mask=mask_cpu)

    assert out.shape == (2, 5, D_MODEL)
    assert torch.isfinite(out).all()
