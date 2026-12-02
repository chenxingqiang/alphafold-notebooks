"""A small YAML subset loader and dumper.

The subset is what the checked-in configs use: nested mappings, lists of
mappings, scalars, and empty ``[]``. It keeps the contract tests free of a
PyYAML dependency.
"""

from __future__ import annotations

import json
from typing import Any


class YamlError(ValueError):
    """The document uses YAML this loader does not accept."""


def load_yaml(text: str) -> Any:
    lines: list[tuple[int, int, str]] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw:
            raise YamlError(f"line {line_number}: tabs are not allowed")
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((line_number, indent, stripped))
    if not lines:
        return None
    value, index = _parse(lines, 0, lines[0][1])
    if index != len(lines):
        line_number = lines[index][0]
        raise YamlError(f"line {line_number}: unexpected content")
    return value


def dump_yaml(data: Any) -> str:
    """Serialize mappings produced by ``TrainingConfig.to_dict``."""
    rendered = _dump(data, 0)
    return rendered if rendered.endswith("\n") else rendered + "\n"


def _parse(lines: list[tuple[int, int, str]], index: int, indent: int) -> tuple[Any, int]:
    if index >= len(lines) or lines[index][1] < indent:
        return None, index
    if lines[index][1] != indent:
        raise YamlError(
            f"line {lines[index][0]}: expected indent {indent}, found {lines[index][1]}"
        )
    if lines[index][2].startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_dict(lines, index, indent)


def _parse_dict(
    lines: list[tuple[int, int, str]],
    index: int,
    indent: int,
) -> tuple[dict[str, Any], int]:
    parsed: dict[str, Any] = {}
    while index < len(lines) and lines[index][1] == indent and not lines[index][2].startswith("- "):
        line_number, _, content = lines[index]
        if ":" not in content:
            raise YamlError(f"line {line_number}: expected a key")
        key, _, rest = content.partition(":")
        key = key.strip()
        rest = rest.strip()
        index += 1
        if rest == "":
            value, index = _parse(lines, index, indent + 2)
        elif rest == "[]":
            value = []
        elif rest == "{}":
            value = {}
        else:
            value = _scalar(rest)
        parsed[key] = value
    return parsed, index


def _parse_list(
    lines: list[tuple[int, int, str]],
    index: int,
    indent: int,
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(lines) and lines[index][1] == indent and lines[index][2].startswith("- "):
        content = lines[index][2][2:].strip()
        index += 1
        if content == "":
            child, index = _parse(lines, index, indent + 2)
            items.append(child)
            continue
        if ":" in content and not content.startswith(("'", '"')):
            key, _, rest = content.partition(":")
            item: dict[str, Any] = {}
            rest = rest.strip()
            if rest == "":
                child, index = _parse(lines, index, indent + 2)
                item[key.strip()] = child
            else:
                item[key.strip()] = _scalar(rest)
            if (
                index < len(lines)
                and lines[index][1] == indent + 2
                and not lines[index][2].startswith("- ")
            ):
                extra, index = _parse_dict(lines, index, indent + 2)
                item.update(extra)
            items.append(item)
            continue
        items.append(_scalar(content))
    return items, index


def _scalar(raw: str) -> Any:
    if raw in {"null", "~"}:
        return None
    if raw == "true":
        return True
    if raw == "false":
        return False
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}:
        if raw[0] == '"':
            return json.loads(raw)
        return raw[1:-1]
    if _is_int(raw):
        return int(raw)
    if _is_float(raw):
        return float(raw)
    return raw


def _is_int(raw: str) -> bool:
    if raw.startswith("-"):
        raw = raw[1:]
    return bool(raw) and raw.isdigit()


def _is_float(raw: str) -> bool:
    if raw.startswith("-"):
        raw = raw[1:]
    if raw.count(".") != 1:
        return False
    left, right = raw.split(".")
    return bool(left) and left.isdigit() and bool(right) and right.isdigit()


def _dump(data: Any, indent: int) -> str:
    pad = " " * indent
    if isinstance(data, dict):
        lines: list[str] = []
        for key, value in data.items():
            if isinstance(value, dict) and value:
                lines.append(f"{pad}{key}:")
                lines.append(_dump(value, indent + 2).rstrip("\n"))
            elif isinstance(value, list) and value:
                lines.append(f"{pad}{key}:")
                lines.append(_dump(value, indent + 2).rstrip("\n"))
            elif isinstance(value, list):
                lines.append(f"{pad}{key}: []")
            elif isinstance(value, dict):
                lines.append(f"{pad}{key}: {{}}")
            else:
                lines.append(f"{pad}{key}: {_format_scalar(value)}")
        return "\n".join(lines) + "\n"
    if isinstance(data, list):
        lines = []
        for item in data:
            if not isinstance(item, dict) or not item:
                lines.append(f"{pad}- {_format_scalar(item)}")
                continue
            first_key = next(iter(item))
            first_value = item[first_key]
            if isinstance(first_value, (dict, list)):
                raise YamlError("nested values cannot lead a list item")
            lines.append(f"{pad}- {first_key}: {_format_scalar(first_value)}")
            rest = {key: value for key, value in item.items() if key != first_key}
            if rest:
                lines.append(_dump(rest, indent + 2).rstrip("\n"))
        return "\n".join(lines) + "\n"
    return f"{pad}{_format_scalar(data)}\n"


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".12g")
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise YamlError(f"cannot serialize {type(value).__name__}")
