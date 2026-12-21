"""JSON 配置文件与 protobuf 配置消息之间的互转工具。

约定：JSON 是 protobuf 的规范 JSON 映射（protobuf canonical JSON），
所以 JSON 侧严格校验：不允许注释、尾逗号、重复 key，枚举必须用枚举名。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from google.protobuf import json_format
from google.protobuf.message import Message

# protobuf 消息类型（例如 pb.ModelConfig），泛型用于让返回值保持具体类型
_T = TypeVar("_T", bound=Message)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """json.loads 的 object_pairs_hook：拒绝重复 key。

    标准 json.loads 遇到重复 key 会静默保留最后一个，容易掩盖复制粘贴错误，
    这里显式抛 ValueError。
    """
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"invalid JSON: duplicate key {key!r}")
        result[key] = value
    return result


def json_to_proto(path: Path, message_cls: type[_T]) -> _T:
    """读取 JSON 文件并解析为指定 protobuf 消息类型。

    Args:
        path: JSON 配置文件路径。
        message_cls: 目标 protobuf 消息类（如 ``pb.ModelConfig``）。

    Returns:
        解析完成、已通过字段名/类型/枚举校验的 protobuf 消息实例。

    Raises:
        ValueError: JSON 非法、重复 key、根不是 object、未知字段、类型或枚举非法。
    """
    try:
        # object_pairs_hook 用于拒绝重复 key
        raw: object = json.loads(
            Path(path).read_text(), object_pairs_hook=_reject_duplicate_keys
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a JSON object")
    message: _T = message_cls()
    try:
        # ignore_unknown_fields=False：出现 schema 之外的字段立即报错
        json_format.ParseDict(raw, message, ignore_unknown_fields=False)
    except json_format.ParseError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return message


def proto_to_dict(message: Message) -> dict[str, object]:
    """把 protobuf 消息转成普通 dict（保持 snake_case 字段名，枚举输出名字）。"""
    return json_format.MessageToDict(
        message, preserving_proto_field_name=True
    )


def proto_to_json(message: Message) -> str:
    """把 protobuf 消息序列化为 JSON 文本（2 空格缩进、snake_case、枚举名）。"""
    return json_format.MessageToJson(
        message,
        preserving_proto_field_name=True,
        indent=2,
        ensure_ascii=False,
    ) + "\n"


def write_proto_json(message: Message, path: Path) -> None:
    """把 protobuf 消息写入 JSON 文件。"""
    Path(path).write_text(proto_to_json(message))
