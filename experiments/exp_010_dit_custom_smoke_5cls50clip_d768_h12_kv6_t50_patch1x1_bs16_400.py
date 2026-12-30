#!/usr/bin/env python
"""exp_010：基于 exp_009 的 smoke 测试（当前 MMDiT + 低秩 adaLN + final adaLN 代码）。

配置（沿用 exp_009）：5 类 × 10 clips = 50 clips 子集；d768 / h12 / kv6 / 12 层 /
T_total=50 / patch 1×1×1 / grad_checkpoint；bs=16、400 步、warmup 40、lr=3e-4、
cosine→eta_min=1e-5；eval_every=2000、checkpoint_every=500、sample_every=0、
test_loss_every=1、test_loss_samples=0（16 条 GPU 常驻 test 子集）。

与 exp_009 的区别（均为模型代码变化，配置相同）：
- t embedding：离散 T 缩放到 [0, 1000) 再 sinusoidal（频率分辨率修复）+ 2 层 MLP；
- t 只通过 adaLN 的 step_t_cond 注入，cond 流仅 text tokens（不再拼 t token）；
- 输出头前新增 FinalAdalnZero（无仿射 LN + step_t_cond 条件 shift/scale）；
- adaLN 为低秩 MLP（d→d/8→3d），cond 流 FFN 保持窄版 d→d；mask 统一 bool 语义。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_010_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400.py

输出：outputs/exp_010_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400/
TensorBoard：scripts/tensorboard.sh exp_010_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_010_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_400.json"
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
