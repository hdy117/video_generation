#!/usr/bin/env python
"""exp_002：DiTCustom 全量训练（model_dit.json，bs=48，20k 步，lr=3e-4）。

超参：AdamW，linear warmup 200 步，cosine 衰减到 eta_min=1e-5，bf16，
EMA 0.9999，每 5k 步 checkpoint + 固定 prompt 采样。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_002_dit_custom_full_bs48_20k_lr3e4.py

输出：outputs/exp_002_dit_custom_full_bs48_20k_lr3e4/
TensorBoard：scripts/tensorboard.sh exp_002_dit_custom_full_bs48_20k_lr3e4
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_002_dit_custom_full_bs48_20k_lr3e4.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None  # 全量 train split
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
