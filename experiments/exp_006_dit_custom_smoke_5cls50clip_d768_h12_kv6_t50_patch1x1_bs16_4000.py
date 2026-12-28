#!/usr/bin/env python
"""exp_006：基于 exp_005 的 smoke 测试，patch 改为 1×1×1（不再空间下采样 1/4），训练 4k 步。

与 exp_005 相同：5 类 × 10 clips = 50 clips 子集；模型 d768 / h12 / kv6 / 12 层 /
T_total=50 / grad_checkpoint；bs=16、warmup=200、lr 3e-4、cosine→eta_min=1e-5、
eval_every=2000、checkpoint_every=2000、sample_every=0、test_loss_every=1、
test_loss_samples=0（16 条 GPU 常驻 test 子集）。
区别：
- 模型配置 configs/model_dit_d768_h12_kv6_t50_patch1x1.json：patch 1×1×1
  （不缩小空间分辨率，patch_dim 64→16，token 1040→3900 = 13×15×20）
- steps=4000（eval/ckpt 在 step 2000 与 4000；best 仅 step > 2000 → 候选 4000）

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_006_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_4000.py

输出：outputs/exp_006_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_4000/
TensorBoard：scripts/tensorboard.sh exp_006_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_4000
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_006_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_4000.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
# 类别 0,1,2,3,4 各取前 10 条 train clip（同 exp_005，共 50 clips）
INDICES: list[int] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
    271, 272, 273, 274, 275, 276, 277, 278, 279, 280,
]

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
