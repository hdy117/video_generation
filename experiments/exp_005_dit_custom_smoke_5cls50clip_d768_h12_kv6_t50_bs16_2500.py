#!/usr/bin/env python
"""exp_005：小数据子集 smoke 测试（5 类 × 10 clips = 50 clips；模型配置同 exp_004）。

- 模型配置：configs/model_dit_d768_h12_kv6_t50.json（d768 / h12 / kv6 / 12 层 /
  T_total=50 / grad_checkpoint=true）
- 数据子集：train 类别 0,1,2,3,4 各取前 10 条，共 50 clips（INDICES 显式固定）
- 训练：batch_size=16（50/16 -> 3 batches/epoch，drop_last，约 833 epochs）、
  steps=2500、lr=3e-4、warmup 200、cosine→eta_min=1e-5、AdamW、bf16、EMA 0.9999
- 评估规范：eval_every=2000、checkpoint_every=2000、sample_every=0、
  test_loss_every=1、test_loss_samples=0（= batch_size=16 子集常驻 GPU，每步算 test/loss）
  eval/ckpt 在 step 2000 / 2500（最后一步）；best 候选 step 2000/2500（>1250）；
  训练后自动 eval_best/ + eval_final/

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_005_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_bs16_2500.py

输出：outputs/exp_005_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_bs16_2500/
TensorBoard：scripts/tensorboard.sh exp_005_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_bs16_2500
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_005_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_bs16_2500.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
# 类别 0,1,2,3,4 各取前 10 条 train clip（共 50 clips）
INDICES: list[int] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
    271, 272, 273, 274, 275, 276, 277, 278, 279, 280,
]

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
