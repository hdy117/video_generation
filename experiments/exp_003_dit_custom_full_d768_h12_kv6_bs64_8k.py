#!/usr/bin/env python
"""exp_003：DiTCustom 大模型全量训练（d768 / h12 / kv6，bs=64，8k 步，lr=3e-4）。

超参：d_model=768、n_head=12、n_kv_head=6（GQA，kv head dim=64）、12 层、
ffn_factor=4、grad_checkpoint=true；AdamW，linear warmup 300 步，
cosine 衰减到 eta_min=1e-5，bf16，EMA 0.9999；按实验规范每 2k 步
保存 checkpoint + 全 51 类 eval（best 仅在 step > 4000 后判定）。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_003_dit_custom_full_d768_h12_kv6_bs64_8k.py

输出：outputs/exp_003_dit_custom_full_d768_h12_kv6_bs64_8k/
TensorBoard：scripts/tensorboard.sh exp_003_dit_custom_full_d768_h12_kv6_bs64_8k
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_003_dit_custom_full_d768_h12_kv6_bs64_8k.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None  # 全量 train split
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
