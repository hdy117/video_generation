#!/usr/bin/env python
"""从 proto/*.proto 重新生成 vg 配置的 protobuf stub（.py + .pyi）。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# 仓库根目录、proto 源目录、生成产物目录
ROOT: Path = Path(__file__).resolve().parents[1]
PROTO_DIR: Path = ROOT / "proto"
OUT_DIR: Path = ROOT / "vg" / "proto"
PROTO_FILES: tuple[str, ...] = ("vg_config.proto",)


def main() -> int:
    """调用 protoc 生成 .py 与 .pyi，返回退出码。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    init = OUT_DIR / "__init__.py"
    if not init.exists():
        init.write_text('"""Generated protobuf config modules."""\n')
    cmd: list[str] = [
        "protoc",
        f"-I{PROTO_DIR}",
        f"--python_out={OUT_DIR}",
        f"--pyi_out={OUT_DIR}",
        *[str(PROTO_DIR / name) for name in PROTO_FILES],
    ]
    result: subprocess.CompletedProcess = subprocess.run(cmd, check=False)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
