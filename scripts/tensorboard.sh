#!/usr/bin/env bash
# 启动 TensorBoard 查看训练曲线（loss / grad_norm / lr / step_time_s / peak_vram_mb）。
#
# 用法（任意目录可执行）：
#   scripts/tensorboard.sh                          # 所有实验（--logdir outputs）
#   scripts/tensorboard.sh exp_001_dit_custom_overfit_clip8_bs8_2k   # 单个实验
#   scripts/tensorboard.sh all 6007                 # 指定端口
#   scripts/tensorboard.sh outputs/exp_001_.../tensorboard 6007      # 直接给事件目录
#   BIND_ALL=1 scripts/tensorboard.sh               # 允许远程访问（--bind_all）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-all}"
PORT="${2:-6006}"

if [[ "${TARGET}" == "-h" || "${TARGET}" == "--help" ]]; then
  sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [[ "${TARGET}" == "all" || "${TARGET}" == "outputs" ]]; then
  LOGDIR="${REPO_ROOT}/outputs"
elif [[ -d "${TARGET}" ]]; then
  LOGDIR="${TARGET}"
else
  # 允许只写实验名（exp_<NNN>_...）
  CANDIDATE="${REPO_ROOT}/outputs/${TARGET}/tensorboard"
  if [[ -d "${CANDIDATE}" ]]; then
    LOGDIR="${CANDIDATE}"
  else
    echo "error: tensorboard dir not found for '${TARGET}'" >&2
    echo "       looked for: ${TARGET} and ${CANDIDATE}" >&2
    echo "hint: available experiments:" >&2
    ls -d "${REPO_ROOT}"/outputs/exp_*/ 2>/dev/null | sed 's#.*/outputs/##; s#/$##; s/^/  /' >&2 || true
    exit 1
  fi
fi

EXTRA=()
if [[ "${BIND_ALL:-0}" == "1" ]]; then
  EXTRA+=(--bind_all)
fi

echo "TensorBoard logdir: ${LOGDIR}"
echo "Open: http://localhost:${PORT}"
exec tensorboard --logdir "${LOGDIR}" --port "${PORT}" "${EXTRA[@]}"
