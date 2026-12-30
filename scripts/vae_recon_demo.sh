#!/usr/bin/env bash
# 运行 VAE encode→decode 重建对比 demo（test split，5 类 demo clip + 每类 2 条统计）。
#
# 用法（任意目录可执行）：
#   scripts/vae_recon_demo.sh
#
# 产物写入 outputs/vae_recon_demo/（videos/、grids/、report.json）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHONPATH=. python scripts/vae_recon_demo.py \
  --split test \
  --classes 0,1,2,3,4 \
  --stats-per-class 2
