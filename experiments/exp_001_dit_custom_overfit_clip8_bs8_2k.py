#!/usr/bin/env python
"""exp_001：DiTCustom 8-clip overfit（真实 model_dit.json，bs=8，2000 steps）。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_001_dit_custom_overfit_clip8_bs8_2k.py

输出：outputs/exp_001_dit_custom_overfit_clip8_bs8_2k/
TensorBoard：tensorboard --logdir outputs/exp_001_dit_custom_overfit_clip8_bs8_2k/tensorboard
"""

from pathlib import Path

from vg.experiment import run_experiment

# 实验配置（文件名/numbering 体现主要配置：arch=dit_custom, overfit, clip8, bs8, 2k steps）
CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_001_dit_custom_overfit_clip8_bs8_2k.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int = 8
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
