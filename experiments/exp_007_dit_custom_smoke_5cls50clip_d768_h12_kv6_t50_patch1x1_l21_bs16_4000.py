#!/usr/bin/env python
"""exp_007：基于 exp_006 的 smoke 测试，n_layer 12 → 21。

配置（沿用 exp_006）：5 类 × 10 clips = 50 clips 子集（类 0..4 在更新后 train cache
中的前 10 条，INDICES 固定）；d768 / h12 / kv6 / T_total=50 / patch 1×1×1 /
grad_checkpoint=true；bs=16、总 2000 步（从 step_4.pt 续跑，resume_from 见 JSON）、
warmup 200、lr=3e-4、cosine→eta_min=1e-5；eval_every=200（每 200 步对训练用到的
5 类 eval 一次）、checkpoint_every=2000、sample_every=0、test_loss_every=1、
test_loss_samples=0（每步 16 条 GPU 常驻 test 子集，带 latent_mask）。

相对 exp_006 的变化：
- num_layers 12 → 21（模型配置 configs/model_dit_d768_h12_kv6_t50_patch1x1_l21_l31.json）
- 数据使用更新后的可变长度 cache（最长 121 帧 / 31 latent 帧）；模型 latent_frames=31，
  patch 1×1×1 → token 数 31×15×20 = 9300（exp_006 为 3900）；短 clip 通过 mask 训练。
- 每 200 步（200, 400, ..., 2000）eval 一次（仅训练用到的 5 类：5 个视频 +
  169 条 test clip flow loss）；ckpt 在 step 2000；best 仅 step > 1000 →
  候选 step 1200..2000。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_007_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_l21_bs16_4000.py

输出：outputs/exp_007_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_l21_bs16_4000/
TensorBoard：scripts/tensorboard.sh exp_007_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_l21_bs16_4000
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_007_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_l21_bs16_4000.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
# 类别 0,1,2,3,4 各取前 10 条（更新后可变长度 train cache 的 row 下标，共 50 clips）
INDICES: list[int] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    179, 180, 181, 182, 183, 184, 185, 186, 187, 188,
    271, 272, 273, 274, 275, 276, 277, 278, 279, 280,
    367, 368, 369, 370, 371, 372, 373, 374, 375, 376,
]

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
