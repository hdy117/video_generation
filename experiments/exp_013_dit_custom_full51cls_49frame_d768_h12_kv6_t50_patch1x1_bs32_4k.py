#!/usr/bin/env python
"""exp_013：全 51 类 49 帧 crop 数据训练（bs32，4k 步，warmup 400，每 1k 步 eval + ckpt）。

- 数据：`data/latents/ucf101_51va_49f_s28`（全 51 类 49 帧裁剪 cache：
  train 5,859 crops / test 2,178 crops；window 49 帧 / stride 28 帧 / overlap 21 帧）
- 模型：`configs/model_dit_d768_h12_kv6_t50_patch1x1.json`（latent_frames=13，
  patch 1×1×1，tokens = 3,900，130.05M 参数）
- 训练：bs=32、4,000 步、warmup 400、lr=3e-4 cosine→eta_min=1e-4、
  grad_checkpoint、bf16、EMA 0.9999、prompt_dropout 0.1
- eval：每 1,000 步（step 1000/2000/3000/4000）全 51 类 eval（51 个 49 帧视频 +
  2,178 条 test crop flow loss + CLIPScore），`checkpoint_every=1000` 保存
  `step_1000/2000/3000/4000.pt`；best 仅 step > 2000 后判定；训练后 eval_best + eval_final。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_013_dit_custom_full51cls_49frame_d768_h12_kv6_t50_patch1x1_bs32_4k.py

输出：outputs/exp_013_dit_custom_full51cls_49frame_d768_h12_kv6_t50_patch1x1_bs32_4k/
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_013_dit_custom_full51cls_49frame_d768_h12_kv6_t50_patch1x1_bs32_4k.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
