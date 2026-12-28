#!/usr/bin/env python
"""exp_008：基于 exp_006 的 smoke 测试，训练 1000 步，每 500 步保存 checkpoint。

配置（沿用 exp_006）：5 类 × 10 clips = 50 clips 子集；d768 / h12 / kv6 / 12 层 /
T_total=50 / patch 1×1×1 / grad_checkpoint；bs=16、1000 步、warmup 200、lr=3e-4、
cosine→eta_min=1e-5；eval_every=2000、checkpoint_every=500、sample_every=0、
test_loss_every=1、test_loss_samples=0（16 条 GPU 常驻 test 子集）。

与 exp_006 的区别：
- steps 4000 → 1000；checkpoint_every 2000 → 500（step 500 与 1000 保存 ckpt）
- 模型配置 configs/model_dit_d768_h12_kv6_t50_patch1x1_l31.json：latent_frames=13 → 31
  （适配更新后的可变长度数据，最长 121 帧 / 31 latent 帧；patch 1×1×1 → tokens 9300）
- 当前模型为 2 分支 SDPA（self + text）+ 共享 FFN，t_embedding 作为额外 token 用
  torch.cat 拼到 x_seq 前面（不走 cross-attn）
- eval 仅覆盖训练用到的 5 类（5 个视频 + 169 条 test clip flow loss）；eval_every=2000
  在 1000 步内只在最后一步触发（step 1000），best 仅 step > 500 → step 1000

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_008_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_1000.py

输出：outputs/exp_008_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_1000/
TensorBoard：scripts/tensorboard.sh exp_008_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_1000
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_008_dit_custom_smoke_5cls50clip_d768_h12_kv6_t50_patch1x1_bs16_1000.json"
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
