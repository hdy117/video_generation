#!/usr/bin/env python
"""exp_012：5 类 50 clip smoke（每个 clip 都是 49 帧），基于 exp_011 的 49 帧配置。

数据：`data/latents/ucf101_51va_49f_s28_5cls`（5 类 49 帧裁剪 cache）
- 每个 crop 都是 49 帧视频（latent 13 帧）；从 5 类中每类取前 10 条 T>=49 的源 clip 的
  start=0 crop（50 个不同源 clip，每类 10 条），作为 50-clip smoke 子集（INDICES）。
- 模型 `configs/model_dit_d768_h12_kv6_t50_patch1x1.json`（latent_frames=13，tokens 3900）。
- 训练：bs16、400 步、warmup 40、lr 3e-4 cosine、eta_min=1e-4，其余同 exp_011。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_012_dit_custom_smoke_5cls50clip_49frame_d768_h12_kv6_t50_patch1x1_bs16_400.py

输出：outputs/exp_012_dit_custom_smoke_5cls50clip_49frame_d768_h12_kv6_t50_patch1x1_bs16_400/
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_012_dit_custom_smoke_5cls50clip_49frame_d768_h12_kv6_t50_patch1x1_bs16_400.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None
# 5 类 × 10 条不同源 clip 的 start=0 49 帧 crop（crop cache 行下标，共 50 个）
INDICES: list[int] = [
    0, 1, 3, 6, 7, 9, 11, 13, 15, 16,
    114, 115, 117, 120, 123, 125, 127, 129, 130, 132,
    204, 207, 210, 213, 216, 217, 219, 221, 222, 223,
    317, 319, 320, 322, 323, 325, 326, 327, 328, 329,
    412, 413, 414, 415, 416, 418, 419, 420, 421, 422,
]

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
