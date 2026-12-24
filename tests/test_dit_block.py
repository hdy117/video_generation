"""Tests for DiTBlock (adaLN-Zero modulation, shapes, mask, gradients)."""

from __future__ import annotations

import pytest
import torch

from vg.models import DiTBlock

D_MODEL: int = 32
N_HEAD: int = 4
BATCH: int = 2
N_TOKENS: int = 7
LKV: int = 5


def _make_block(d_model: int = D_MODEL, n_head: int = N_HEAD) -> DiTBlock:
    return DiTBlock(
        d_model=d_model, n_head=n_head, n_kv_head=n_head, drop_out=0.0
    ).eval()


def _randomize_modulation(block: DiTBlock) -> None:
    # 打破 adaLN-Zero 零初始化，让各子层真正参与计算
    with torch.no_grad():
        block.adaLN_modulation.mlp[-1].weight.normal_(0.0, 0.1)
        block.adaLN_modulation.mlp[-1].bias.normal_(0.0, 0.1)


def test_dit_block_preserves_shape() -> None:
    block = _make_block()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    out = block(x, cond, context)

    assert out.shape == (BATCH, N_TOKENS, D_MODEL)
    assert torch.isfinite(out).all()


def test_dit_block_is_identity_at_init() -> None:
    # adaLN-Zero：调制 MLP 零初始化 -> shift/scale/gate 全 0 -> block 是恒等映射
    block = _make_block()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    out = block(x, cond, context)

    assert torch.allclose(out, x, atol=1e-6)


def test_dit_block_changes_output_when_modulation_is_nonzero() -> None:
    block = _make_block()
    _randomize_modulation(block)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    out = block(x, cond, context)

    assert not torch.allclose(out, x, atol=1e-5)


def test_dit_block_condition_changes_output() -> None:
    block = _make_block()
    _randomize_modulation(block)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)
    cond_a = torch.randn(BATCH, D_MODEL)
    cond_b = torch.randn(BATCH, D_MODEL)

    out_a = block(x, cond_a, context)
    out_b = block(x, cond_b, context)

    assert not torch.allclose(out_a, out_b, atol=1e-5)


def test_dit_block_context_mask_blocks_padding_tokens() -> None:
    # 关闭 gate 归零影响：用 gate=1 的调制 + mask 只验证 softmax 屏蔽 padding
    block = _make_block()
    _randomize_modulation(block)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)
    mask = torch.zeros(BATCH, LKV, dtype=torch.bool)
    mask[:, :3] = True
    context_changed = context.clone()
    context_changed[:, 3:] += 100.0

    baseline = block(x, cond, context, attn_mask=mask)
    out = block(x, cond, context_changed, attn_mask=mask)

    # padding 位置（3..4）被屏蔽：改动它们不影响输出
    assert torch.allclose(out, baseline, atol=1e-5)


def test_dit_block_accepts_uint8_context_mask() -> None:
    block = _make_block()
    _randomize_modulation(block)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)
    mask_u8 = torch.zeros(BATCH, LKV, dtype=torch.uint8)
    mask_u8[:, :3] = 1

    out = block(x, cond, context, attn_mask=mask_u8)

    assert out.shape == (BATCH, N_TOKENS, D_MODEL)
    assert torch.isfinite(out).all()


def test_dit_block_backward_produces_finite_gradients() -> None:
    block = _make_block()
    _randomize_modulation(block)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL, requires_grad=True)
    cond = torch.randn(BATCH, D_MODEL, requires_grad=True)
    context = torch.randn(BATCH, LKV, D_MODEL, requires_grad=True)

    out = block(x, cond, context)
    out.sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert cond.grad is not None and torch.isfinite(cond.grad).all()
    assert context.grad is not None and torch.isfinite(context.grad).all()
    # 调制 MLP 也应收到梯度
    for param in block.adaLN_modulation.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_dit_block_modulation_nine_vectors() -> None:
    block = _make_block()
    cond = torch.randn(BATCH, D_MODEL)

    vectors = block.adaLN_modulation(cond, dtype=torch.float32)

    assert len(vectors) == 9
    for vec in vectors:
        assert vec.shape == (BATCH, 1, D_MODEL)


def test_dit_block_gqa_heads() -> None:
    block = DiTBlock(d_model=D_MODEL, n_head=N_HEAD, n_kv_head=2, drop_out=0.0).eval()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    out = block(x, cond, context)

    assert out.shape == (BATCH, N_TOKENS, D_MODEL)


def test_dit_block_dtype_follows_x() -> None:
    # 调制 MLP 输出会被 cast 到 x.dtype；这里用一个非默认 dtype 验证不报错
    block = _make_block().to(torch.float64)
    x = torch.randn(BATCH, N_TOKENS, D_MODEL, dtype=torch.float64)
    cond = torch.randn(BATCH, D_MODEL, dtype=torch.float64)
    context = torch.randn(BATCH, LKV, D_MODEL, dtype=torch.float64)

    out = block(x, cond, context)

    assert out.dtype == torch.float64
    assert torch.allclose(out, x, atol=1e-10)


def test_dit_block_rejects_bad_x_rank() -> None:
    block = _make_block()
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    with pytest.raises(ValueError, match="x must be"):
        block(torch.randn(BATCH, D_MODEL), cond, context)


def test_dit_block_rejects_bad_x_last_dim() -> None:
    block = _make_block()
    cond = torch.randn(BATCH, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    with pytest.raises(ValueError, match="last dim"):
        block(torch.randn(BATCH, N_TOKENS, D_MODEL + 1), cond, context)


def test_dit_block_rejects_bad_cond_shape() -> None:
    block = _make_block()
    x = torch.randn(BATCH, N_TOKENS, D_MODEL)
    context = torch.randn(BATCH, LKV, D_MODEL)

    with pytest.raises(ValueError, match="cond must be"):
        block(x, torch.randn(BATCH, 1, D_MODEL), context)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"d_model": 0, "n_head": 4}, "d_model"),
        ({"d_model": 32, "n_head": 0}, "n_head"),
        ({"d_model": 32, "n_head": 4, "mlp_ratio": 0.0}, "mlp_ratio"),
        ({"d_model": 30, "n_head": 4}, "divisible"),
        ({"d_model": 32, "n_head": 4, "mlp_ratio": 0.01}, "ffn_dim"),
    ],
)
def test_dit_block_rejects_bad_config(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        DiTBlock(**kwargs)  # type: ignore[arg-type]
