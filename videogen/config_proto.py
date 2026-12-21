"""Conversion helpers between JSON config files and protobuf config messages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from google.protobuf import json_format
from google.protobuf.message import Message

_T = TypeVar("_T", bound=Message)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """object_pairs_hook: JSON's default silently keeps the last duplicate."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"invalid JSON: duplicate key {key!r}")
        result[key] = value
    return result


def json_to_proto(path: Path, message_cls: type[_T]) -> _T:
    """Load a JSON object into a protobuf message, rejecting unknown fields.

    JSON is the protobuf canonical mapping: strict syntax (no comments,
    trailing commas, or duplicate keys), no implicit YAML booleans, and enum
    names are validated directly by protobuf.
    """
    try:
        raw = json.loads(
            Path(path).read_text(), object_pairs_hook=_reject_duplicate_keys
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config root must be a JSON object")
    message = message_cls()
    try:
        json_format.ParseDict(raw, message, ignore_unknown_fields=False)
    except json_format.ParseError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return message


def proto_to_dict(message: Message) -> dict[str, object]:
    """Convert a protobuf message to a plain dict with original field names."""
    return json_format.MessageToDict(
        message, preserving_proto_field_name=True
    )


def proto_to_json(message: Message) -> str:
    """Serialize a protobuf message to JSON text (snake_case, enum names)."""
    return json_format.MessageToJson(
        message,
        preserving_proto_field_name=True,
        indent=2,
        ensure_ascii=False,
    ) + "\n"


def write_proto_json(message: Message, path: Path) -> None:
    """Write a protobuf message to a JSON file."""
    Path(path).write_text(proto_to_json(message))
