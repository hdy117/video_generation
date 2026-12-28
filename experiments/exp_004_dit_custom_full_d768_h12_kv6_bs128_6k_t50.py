#!/usr/bin/env python
"""exp_004：DiTCustom 大模型全量训练（d768 / h12 / kv6，bs=128，6k 步，T_total=50）。

与 exp_003 相同的其余配置：d_model=768、n_head=12、n_kv_head=6、12 层、
ffn_factor=4、grad_checkpoint=true、lr=3e-4、warmup 300、cosine→eta_min=1e-5、
AdamW、bf16、EMA 0.9999；区别：batch_size=128、steps=6000、T_total=50
（时间步离散 embedding 桶数 25→50）；每 2k 步存 checkpoint + 全 51 类 eval，
best 仅在 step > 3000 后判定（候选 4k/6k）。

运行（仓库根目录）：
    PYTHONPATH=. python experiments/exp_004_dit_custom_full_d768_h12_kv6_bs128_6k_t50.py

输出：outputs/exp_004_dit_custom_full_d768_h12_kv6_bs128_6k_t50/
TensorBoard：scripts/tensorboard.sh exp_004_dit_custom_full_d768_h12_kv6_bs128_6k_t50
"""

from pathlib import Path

from vg.experiment import run_experiment

CONFIG: Path = (
    Path(__file__).resolve().parent
    / "exp_004_dit_custom_full_d768_h12_kv6_bs128_6k_t50.json"
)
ARCH: str = "dit_custom"
MAX_ITEMS: int | None = None  # 全量 train split
INDICES: list[int] | None = None

if __name__ == "__main__":
    run_experiment(CONFIG, arch=ARCH, max_items=MAX_ITEMS, indices=INDICES)
