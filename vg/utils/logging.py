"""基于 loguru 的项目级 logger 工厂。"""

from __future__ import annotations

import os
import sys

from loguru import logger as _logger
from loguru._logger import Logger

# 不传 name 时使用的默认名字
_DEFAULT_NAME: str = "vg"
# 日志行格式：时间 | 级别 | logger 名字 | 消息
_FORMAT: str = "{time:HH:mm:ss} | {level:<8} | {extra[name]} | {message}\n"
# stderr sink 是否已配置（每进程只配置一次）
_configured: bool = False


def get_logger(name: str = _DEFAULT_NAME) -> Logger:
    """返回绑定了名字的 loguru logger。

    首次调用时配置 stderr sink（每进程只配置一次）；级别取环境变量
    ``VG_LOG_LEVEL``（默认 ``INFO``）。用法示例::

        from vg.utils import get_logger
        log = get_logger(__name__)
        log.info("step done")
    """
    global _configured
    if not _configured:
        level: str = os.environ.get("VG_LOG_LEVEL", "INFO").upper()
        # 清掉 loguru 默认的 handler，换成带 name 的统一格式
        _logger.remove()
        _logger.add(sys.stderr, level=level, format=_FORMAT, colorize=True)
        _configured = True
    return _logger.bind(name=name)
