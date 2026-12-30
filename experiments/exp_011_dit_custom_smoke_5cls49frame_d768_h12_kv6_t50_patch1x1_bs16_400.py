#!/usr/bin/env python
"""exp_011：基于 exp_010 的 49 帧视频配置 smoke 实验（5 类裁剪 latent cache，400 步）。

配置（沿用 exp_010，仅改数据/模型长度与 eta_min）：
- 数据：49 帧窗口裁剪 latent cache `data/latents/ucf101_51va_49f_s28_5cls`
  （5 类 0,1,2,3,4；窗口 49 帧 = latent 13 帧；stride 28 帧，相邻 crop 重叠 21 帧
  <= 49/2；每个 crop 独立 VAE encode；train 448 crops / test 186 crops）
- 模型：`configs/model_dit_d768_h12_kv6_t50_patch1x1.json`（latent_frames=13，
  patch 1×1×1，tokens = 13×15×20 = 3900，130.05M 参数）
- 训练：bs=16、400 步、warmup 40、lr=3e-4、cosine→eta_min=1e-4（exp_010 为 1e-5）、
  grad_checkpoint、bf16、EMA 0.9999、prompt_dropout 0.1
- eval：5 类 canonical prompt（13 帧 latent → 49 帧视频）+ 186 条 test crop flow loss；
  eval_every=2000（400 步内只在 step 400 触发一次），checkpoint_every=500；
  test_loss_every=1（16 条 test crop 子集 GPU 常驻）

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_011_dit_custom_smoke_5cls49frame_d768_h12_kv6_t50_patch1x1_bs16_400.py

输出：outputs/exp_011_dit_custom_smoke_5cls49frame_d768_h12_kv6_t50_patch1x1_bs16_400/
TensorBoard：scripts/tensorboard.sh exp_011_dit_custom_smoke_5cls49frame_d768_h12_kv6_t50_patch1x1_bs16_400
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_011_dit_custom_smoke_5cls49frame_d768_h12_kv6_t50_patch1x1_bs16_400.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
