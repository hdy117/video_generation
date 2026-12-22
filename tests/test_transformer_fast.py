"""Tests for SelfAttentionFast / CrossAttentionFast (shape, causal, GQA, validation)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vg.models import CrossAttentionFast, SelfAttentionFast
from vg.models.attention_base import AttentionBase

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


def _causal_module(max_kv_cache: int) -> SelfAttentionFast:
    return SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        is_causal=True,
        max_kv_cache=max_kv_cache,
        drop_out=0.0,
    ).eval()


def test_inference_without_cache_matches_forward() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 7, D_MODEL)

    out: torch.Tensor = module.inference(x)

    assert torch.allclose(out, module.forward(x), atol=1e-6)
    assert module.kv_cache is None


def test_inference_prefill_matches_causal_forward() -> None:
    module = _causal_module(max_kv_cache=16)
    x: torch.Tensor = torch.randn(2, 7, D_MODEL)

    out: torch.Tensor = module.inference(x)

    assert torch.allclose(out, module.forward(x), atol=1e-6)
    assert module.kv_cache is not None
    assert module.kv_cache.length == 7


def test_inference_decode_step_matches_full_forward() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        max_kv_cache=16,
        drop_out=0.0,
    ).eval()
    x_prefill: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_decode: torch.Tensor = torch.randn(2, 1, D_MODEL)

    module.inference(x_prefill)
    out_decode: torch.Tensor = module.inference(x_decode)

    full: torch.Tensor = module.forward(torch.cat([x_prefill, x_decode], dim=1))
    assert torch.allclose(out_decode, full[:, -1:], atol=1e-5)


def test_inference_causal_decode_step_matches_full_forward() -> None:
    module = _causal_module(max_kv_cache=16)
    x_prefill: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_decode: torch.Tensor = torch.randn(2, 1, D_MODEL)

    module.inference(x_prefill)
    out_decode: torch.Tensor = module.inference(x_decode)

    full: torch.Tensor = module.forward(torch.cat([x_prefill, x_decode], dim=1))
    assert torch.allclose(out_decode, full[:, -1:], atol=1e-5)


def test_inference_causal_multi_token_decode_matches_full_forward() -> None:
    module = _causal_module(max_kv_cache=16)
    x_prefill: torch.Tensor = torch.randn(2, 4, D_MODEL)
    x_decode: torch.Tensor = torch.randn(2, 2, D_MODEL)

    module.inference(x_prefill)
    out_decode: torch.Tensor = module.inference(x_decode)

    full: torch.Tensor = module.forward(torch.cat([x_prefill, x_decode], dim=1))
    assert torch.allclose(out_decode, full[:, -2:], atol=1e-5)


def test_inference_cache_wraps_around_capacity() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        max_kv_cache=4,
        drop_out=0.0,
    ).eval()
    xs: list[torch.Tensor] = [torch.randn(2, 1, D_MODEL) for _ in range(5)]
    module.inference(xs[0])
    module.inference(xs[1])
    for step in xs[2:]:
        out_decode: torch.Tensor = module.inference(step)

    assert module.kv_cache is not None
    assert module.kv_cache.length == 4
    # 只保留最后 4 个 token：decode 输出 == 对最后 4 个 token 的非因果 forward 的最后 1 个
    recent: torch.Tensor = torch.cat(xs[-4:], dim=1)
    expected: torch.Tensor = module.forward(recent)[:, -1:]
    assert torch.allclose(out_decode, expected, atol=1e-5)


def test_inference_cache_recreated_for_new_lead_dims() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        max_kv_cache=8,
        drop_out=0.0,
    ).eval()
    module.inference(torch.randn(2, 3, D_MODEL))

    out: torch.Tensor = module.inference(torch.randn(3, 3, D_MODEL))

    assert out.shape == (3, 3, D_MODEL)
    assert module.kv_cache is not None
    assert module.kv_cache.lead_dims == (3,)
    assert module.kv_cache.length == 3


def test_reset_cache_restarts_sequence() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        max_kv_cache=8,
        drop_out=0.0,
    ).eval()
    module.inference(torch.randn(2, 4, D_MODEL))

    module.reset_cache()
    x: torch.Tensor = torch.randn(2, 3, D_MODEL)
    out: torch.Tensor = module.inference(x)

    assert module.kv_cache is not None
    assert module.kv_cache.length == 3
    assert torch.allclose(out, module.forward(x), atol=1e-6)


def test_inference_gqa_decode_matches_full_forward() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=2,
        max_kv_cache=16,
        drop_out=0.0,
    ).eval()
    x_prefill: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_decode: torch.Tensor = torch.randn(2, 1, D_MODEL)

    module.inference(x_prefill)
    out_decode: torch.Tensor = module.inference(x_decode)

    full: torch.Tensor = module.forward(torch.cat([x_prefill, x_decode], dim=1))
    assert torch.allclose(out_decode, full[:, -1:], atol=1e-5)


def test_inference_noncausal_multi_token_decode_attends_all_cache() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_kv_head=N_HEAD,
        is_causal=False,
        max_kv_cache=16,
        drop_out=0.0,
    ).eval()
    x_prefill: torch.Tensor = torch.randn(2, 4, D_MODEL)
    x_decode: torch.Tensor = torch.randn(2, 2, D_MODEL)

    module.inference(x_prefill)
    out_decode: torch.Tensor = module.inference(x_decode)

    # 非 causal：decode 的每个 query 看全部 cache（历史 + 本次 chunk），
    # 与对拼接序列做一次 forward 的最后 2 个输出一致
    full: torch.Tensor = module.forward(torch.cat([x_prefill, x_decode], dim=1))
    assert torch.allclose(out_decode, full[:, -2:], atol=1e-5)


def test_reset_cache_before_any_inference_is_noop() -> None:
    module = SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    assert module.kv_cache is None

    module.reset_cache()

    assert module.kv_cache is None


def test_cross_attention_inference_matches_forward() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask: torch.Tensor = torch.zeros(2, 9, dtype=torch.uint8)
    mask[:, :4] = 1

    assert torch.allclose(
        module.inference(x, x_kv), module.forward(x, x_kv), atol=1e-6
    )
    assert torch.allclose(
        module.inference(x, x_kv, attn_mask=mask),
        module.forward(x, x_kv, attn_mask=mask),
        atol=1e-6,
    )


def test_cross_attention_accepts_3d_mask() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_3d: torch.Tensor = torch.zeros(2, 5, 9, dtype=torch.bool)
    mask_3d[:, :, :4] = True

    out: torch.Tensor = module(x, x_kv, attn_mask=mask_3d)

    assert out.shape == (2, 5, D_MODEL)
    assert torch.isfinite(out).all()


def test_cross_attention_rejects_mask_with_bad_ndim() -> None:
    module = CrossAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    # 0 维 scalar mask 没有任何 token 维，必须拒绝
    mask_0d: torch.Tensor = torch.tensor(True)

    with pytest.raises(ValueError, match="attn_mask"):
        module(x, x_kv, attn_mask=mask_0d)


def test_cross_attention_rejects_mask_batch_mismatch() -> None:
    module = CrossAttentionFast(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD)
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask: torch.Tensor = torch.ones(3, 1, 1, 9, dtype=torch.bool)

    with pytest.raises(ValueError, match="attn_mask batch"):
        module(x, x_kv, attn_mask=mask)


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_non_positive_ffn_factor(bad: int) -> None:
    with pytest.raises(ValueError, match="ffn_factor"):
        SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, ffn_factor=bad)


def test_rejects_non_integer_ffn_factor() -> None:
    with pytest.raises(ValueError, match="integer"):
        SelfAttentionFast(d_model=D_MODEL, n_head=N_HEAD, ffn_factor=2.5)


def test_non_positive_n_kv_head_falls_back_to_n_head() -> None:
    module = SelfAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=0, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)

    assert module.n_kv_head == N_HEAD
    assert module(x).shape == (2, 5, D_MODEL)


def test_attention_base_forward_raises_not_implemented() -> None:
    base: AttentionBase = AttentionBase(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD
    )

    with pytest.raises(NotImplementedError):
        base(torch.randn(2, 5, D_MODEL))


def test_cross_attention_inference_does_not_require_grad() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).train()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL, requires_grad=True)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL, requires_grad=True)

    out: torch.Tensor = module.inference(x, x_kv)

    assert out.requires_grad is False


def test_cross_attention_backward_produces_finite_gradients() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    )
    x: torch.Tensor = torch.randn(2, 5, D_MODEL, requires_grad=True)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL, requires_grad=True)

    out: torch.Tensor = module(x, x_kv)
    out.sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x_kv.grad is not None and torch.isfinite(x_kv.grad).all()


def test_cross_attention_gqa_matches_manual_attention() -> None:
    # GQA: n_kv_head < n_head 时，k/v 组广播到 q 的 head 组
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)

    out: torch.Tensor = module(x, x_kv)

    assert out.shape == (2, 5, D_MODEL)
    # 与手动展开 GQA 后的标准 attention 结果一致
    with torch.no_grad():
        q, k, v = module.qkv_proj_(x, x_kv)
        repeat: int = N_HEAD // 2
        k_rep: torch.Tensor = k.repeat_interleave(repeat, dim=-3)
        v_rep: torch.Tensor = v.repeat_interleave(repeat, dim=-3)
        attn: torch.Tensor = F.scaled_dot_product_attention(
            q, k_rep, v_rep, scale=module.scale_value
        )
        manual: torch.Tensor = attn.transpose(-3, -2).reshape(2, 5, D_MODEL)
        manual = x + module.atten_out_proj(manual)
        manual = manual + module.ffn(module.attn_out_norm(manual))
    assert torch.allclose(out, manual, atol=1e-5)


def test_cross_attention_accepts_additive_float_mask() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    additive: torch.Tensor = torch.zeros(2, 1, 1, 9)
    additive[..., 4:] = float("-inf")

    out: torch.Tensor = module(x, x_kv, attn_mask=additive)

    assert out.shape == (2, 5, D_MODEL)
    assert torch.isfinite(out).all()


def test_cross_attention_batch_one_mask_broadcasts() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_b1: torch.Tensor = torch.zeros(1, 1, 1, 9, dtype=torch.bool)
    mask_b1[..., :4] = True
    mask_b2: torch.Tensor = mask_b1.expand(2, -1, -1, -1)

    out_b1: torch.Tensor = module(x, x_kv, attn_mask=mask_b1)
    out_b2: torch.Tensor = module(x, x_kv, attn_mask=mask_b2)

    assert torch.allclose(out_b1, out_b2, atol=1e-6)


def test_cross_attention_supports_arbitrary_lead_dims_without_mask() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 3, 9, D_MODEL)

    out: torch.Tensor = module(x, x_kv)

    assert out.shape == (2, 3, 5, D_MODEL)


# ---------------------------------------------------------------------------
# attn_mask 通用形状：[*lead_dims, a, b, n_tokens_kv]
#   - 最后一维 = n_tokens_kv（key/value 的 token 数）
#   - a 可为 1 / n_kv_head / n_head（省略即 1）；n_kv_head 维自动展开到 n_head
#   - b 可为 1 / Lq
#   - lead_dims 可为任意前缀，允许广播（例如 batch=1）
#   - 也接受省略维度简写：[*lead, b, kv] / [*lead, kv] / [b, kv] / [kv]
# ---------------------------------------------------------------------------


def test_prepare_attn_mask_accepts_lead_dims_a_b_kv_shape() -> None:
    # [B, n_kv_head, Lq, Lkv] -> head 维 n_kv_head 展开到 n_head
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    mask: torch.Tensor = torch.zeros(2, 3, 2, 5, 9, dtype=torch.bool)
    mask[..., :4] = True

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask, x, 9, n_head=N_HEAD, n_kv_head=2
    )

    assert prepared.shape == (2, 3, N_HEAD, 5, 9)
    assert prepared.dtype == torch.bool
    # 每个 kv head 组（2 个 q head）共享同一 mask
    assert torch.equal(prepared[:, :, 0], mask[:, :, 0])
    assert torch.equal(prepared[:, :, 1], mask[:, :, 0])
    assert torch.equal(prepared[:, :, 2], mask[:, :, 1])
    assert torch.equal(prepared[:, :, 3], mask[:, :, 1])


def test_cross_attention_accepts_per_kv_head_mask() -> None:
    # n_head=4, n_kv_head=2：mask [B, n_kv_head, Lq, Lkv]，第 1 个 kv head 屏蔽后 5 个 token
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_kv: torch.Tensor = torch.ones(2, 2, 5, 9, dtype=torch.bool)
    mask_kv[:, 1, :, 4:] = False

    out: torch.Tensor = module(x, x_kv, attn_mask=mask_kv)
    expected: torch.Tensor = module(
        x, x_kv, attn_mask=mask_kv.repeat_interleave(N_HEAD // 2, dim=1)
    )

    assert out.shape == (2, 5, D_MODEL)
    assert torch.allclose(out, expected, atol=1e-6)


def test_cross_attention_per_kv_head_mask_actually_masks() -> None:
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_kv: torch.Tensor = torch.ones(2, 2, 5, 9, dtype=torch.bool)
    mask_kv[:, :, :, 4:] = False

    baseline: torch.Tensor = module(x, x_kv, attn_mask=mask_kv)
    x_kv_changed: torch.Tensor = x_kv.clone()
    x_kv_changed[:, 4:] += 100.0
    out: torch.Tensor = module(x, x_kv_changed, attn_mask=mask_kv)

    assert torch.allclose(out, baseline, atol=1e-5)


def test_cross_attention_accepts_mask_with_lead_dims() -> None:
    # x: [B, T, Lq, D]，mask: [B, T, a, b, Lkv]
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 3, 9, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 3, 1, 5, 9, dtype=torch.bool)
    mask[..., 4:] = False

    out: torch.Tensor = module(x, x_kv, attn_mask=mask)
    baseline: torch.Tensor = module(x, x_kv)
    x_kv_changed: torch.Tensor = x_kv.clone()
    x_kv_changed[..., 4:, :] += 100.0
    out_changed: torch.Tensor = module(x, x_kv_changed, attn_mask=mask)

    assert out.shape == (2, 3, 5, D_MODEL)
    assert torch.allclose(out_changed, out, atol=1e-5)
    assert not torch.allclose(out, baseline, atol=1e-5)


def test_cross_attention_accepts_broadcast_lead_dims_mask() -> None:
    # x: [B, T, Lq, D]，mask 只带 batch 维（[B, 1, 1, Lkv]）或完全不带（[Lq, Lkv]）
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 3, 9, D_MODEL)
    mask_full: torch.Tensor = torch.ones(2, 1, 1, 9, dtype=torch.bool)
    mask_full[..., 4:] = False

    out: torch.Tensor = module(x, x_kv, attn_mask=mask_full)

    assert out.shape == (2, 3, 5, D_MODEL)


def test_cross_attention_accepts_single_head_mask_for_gqa() -> None:
    # head 维为 1 的 mask 对所有 kv head 生效
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 9, D_MODEL)
    mask_1: torch.Tensor = torch.ones(2, 1, 5, 9, dtype=torch.bool)
    mask_1[:, :, :, 4:] = False

    out: torch.Tensor = module(x, x_kv, attn_mask=mask_1)

    assert out.shape == (2, 5, D_MODEL)
    assert torch.isfinite(out).all()


def test_prepare_attn_mask_rejects_bad_head_dim() -> None:
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 3, 5, 9, dtype=torch.bool)

    with pytest.raises(ValueError, match="attn_mask head"):
        CrossAttentionFast._prepare_attn_mask(
            mask, x, 9, n_head=N_HEAD, n_kv_head=2
        )


def test_prepare_attn_mask_rejects_bad_query_dim() -> None:
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 1, 4, 9, dtype=torch.bool)

    with pytest.raises(ValueError, match="attn_mask query"):
        CrossAttentionFast._prepare_attn_mask(
            mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
        )


def test_prepare_attn_mask_rejects_too_few_dims() -> None:
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.tensor(True)

    with pytest.raises(ValueError, match="attn_mask"):
        CrossAttentionFast._prepare_attn_mask(
            mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
        )


def test_prepare_attn_mask_accepts_1d_kv_shorthand() -> None:
    # [Lkv] -> 所有 lead/head/query 维都补 1
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
    )

    assert prepared.shape == (1, 1, 1, 9)


def test_prepare_attn_mask_accepts_2d_query_shorthand_for_4d_x() -> None:
    # x: [B, T, Lq, D]，mask: [Lq, Lkv] -> [1, 1, 1, Lq, Lkv]（lead 维广播）
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(5, 9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
    )

    assert prepared.shape == (1, 1, 1, 5, 9)


def test_cross_attention_1d_and_2d_shorthand_masks_actually_mask() -> None:
    # x: [B, T, Lq, D]，1D [Lkv] 与 2D [Lq, Lkv] 简写都应屏蔽 padding
    module = CrossAttentionFast(
        d_model=D_MODEL, n_head=N_HEAD, n_kv_head=N_HEAD, drop_out=0.0
    ).eval()
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    x_kv: torch.Tensor = torch.randn(2, 3, 9, D_MODEL)
    mask_1d: torch.Tensor = torch.zeros(9, dtype=torch.bool)
    mask_1d[:4] = True
    mask_2d: torch.Tensor = torch.zeros(5, 9, dtype=torch.bool)
    mask_2d[:, :4] = True
    x_kv_changed: torch.Tensor = x_kv.clone()
    x_kv_changed[..., 4:, :] += 100.0

    for mask in (mask_1d, mask_2d):
        baseline: torch.Tensor = module(x, x_kv, attn_mask=mask)
        out: torch.Tensor = module(x, x_kv_changed, attn_mask=mask)
        assert torch.allclose(out, baseline, atol=1e-5)


def test_prepare_attn_mask_preserves_output_rank() -> None:
    # 输出秩 = x.ndim + 1（[*lead, head, query, kv]），不随输入简写秩变化
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 3, 9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
    )

    assert prepared.ndim == x.ndim + 1
    assert prepared.shape == (2, 3, 1, 1, 9)


def test_prepare_attn_mask_accepts_2d_query_mask_without_batch() -> None:
    # x: [B, Lq, D]，mask: [Lq, Lkv]（首维 != batch 且 == Lq）-> [1, 1, Lq, Lkv]
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(5, 9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(
        mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
    )

    assert prepared.shape == (1, 1, 5, 9)


def test_prepare_attn_mask_rejects_too_many_dims() -> None:
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 3, 4, 5, 9, dtype=torch.bool)

    with pytest.raises(ValueError, match="a, b, n_tokens_kv"):
        CrossAttentionFast._prepare_attn_mask(
            mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
        )


def test_prepare_attn_mask_rejects_non_batch_lead_mismatch() -> None:
    # x: [B, T, Lq, D]，mask lead 维 T 不匹配
    x: torch.Tensor = torch.randn(2, 3, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 4, 1, 5, 9, dtype=torch.bool)

    with pytest.raises(ValueError, match="lead dim 1"):
        CrossAttentionFast._prepare_attn_mask(
            mask, x, 9, n_head=N_HEAD, n_kv_head=N_HEAD
        )


def test_prepare_attn_mask_without_head_info_skips_head_check() -> None:
    x: torch.Tensor = torch.randn(2, 5, D_MODEL)
    mask: torch.Tensor = torch.ones(2, 1, 1, 9, dtype=torch.bool)

    prepared: torch.Tensor = CrossAttentionFast._prepare_attn_mask(mask, x, 9)

    assert prepared.shape == (2, 1, 1, 9)
