#!/usr/bin/env python
"""exp_009：基于 exp_008 的 smoke 测试，5 类 × 10 clips（50 clips），训练 400 步，warmup 40。

配置（沿用 exp_008，仅 steps / warmup 变化）：5 类 × 10 clips = 50 clips 子集；
d768 / h12 / kv6 / 12 层 / T_total=50 / patch 1×1×1 / grad_checkpoint；bs=16、
400 步、warmup 40、lr=3e-4、cosine→eta_min=1e-5；eval_every=2000、
checkpoint_every=500、sample_every=0、test_loss_every=1、test_loss_samples=0
（16 条 GPU 常驻 test 子集）。

与 exp_008 的区别：
- steps 1000 → 400；warmup_steps 200 → 40
- 模型代码为 MMDiT joint attention + 低秩 adaLN-Zero（cond 流 = text + t token）
- 400 步内仅在最后一步（step 400）触发一次 5 类 eval 与 checkpoint 保存；
  best 仅 step > 200 → step 400

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_009_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400.py

输出：outputs/exp_009_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400/
TensorBoard：scripts/tensorboard.sh exp_009_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_009_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400.json"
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
