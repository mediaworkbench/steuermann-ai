"""Change one setting in a YAML file and leave the rest of its text (comments, order,
quoting) as it is. PyYAML can only write a whole file, which drops every comment, so the
position of the setting is looked up and only that part of the text is replaced."""

from __future__ import annotations

import re
from typing import Any

import yaml


def edit_yaml_text(text: str, dotted: str, updated: dict[str, Any]) -> tuple[str, bool]:
    """Return ``(new_text, comments_kept)``.

    ``updated`` is the wanted content of the whole file; it differs from ``text`` only at
    ``dotted``. The edited text is read back and must give exactly ``updated``. Files the
    edit can't handle (e.g. anchors) are written out completely instead, without comments.
    """
    try:
        edited = _edit(text, dotted.split("."), updated)
        if (yaml.safe_load(edited) or {}) == updated:
            return edited, True
    except yaml.YAMLError:
        pass
    return yaml.safe_dump(updated, allow_unicode=True, sort_keys=False), False


def _edit(text: str, parts: list[str], updated: dict[str, Any]) -> str:
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    if node is None:  # empty, or only comments
        return f"{text.rstrip()}\n{_dump(parts[0], updated[parts[0]], 0)}\n".lstrip("\n")
    if node.flow_style:  # "{}" or "{a: 1}" as the whole content
        block = yaml.safe_dump(updated, allow_unicode=True, sort_keys=False).rstrip("\n")
        return text[: node.start_mark.index] + block + text[node.end_mark.index:]

    wanted: Any = updated
    for depth, part in enumerate(parts):
        entry = next(((k, v) for k, v in node.value if k.value == part), None)
        if part not in wanted:
            return _remove(text, *entry) if entry else text
        if entry is None:
            return _insert(text, node, part, wanted[part])
        key_node, value_node = entry
        descend = (
            depth < len(parts) - 1
            and isinstance(value_node, yaml.MappingNode)
            and not value_node.flow_style
            and isinstance(wanted[part], dict)
        )
        if not descend:
            block = _dump(part, wanted[part], key_node.start_mark.column)
            return text[: key_node.start_mark.index] + block.lstrip(" ") + text[_end(text, key_node, value_node):]
        node, wanted = value_node, wanted[part]
    return text


def _dump(key: str, value: Any, indent: int) -> str:
    dumped = yaml.safe_dump({key: value}, allow_unicode=True, sort_keys=False, width=float("inf"))
    return "\n".join(" " * indent + line if line else line for line in dumped.rstrip("\n").split("\n"))


def _end(text: str, key: yaml.Node, value: yaml.Node) -> int:
    """Where the content of an entry ends. A block collection's own end mark is of no use:
    it lies behind the comments that follow the collection."""
    while isinstance(value, yaml.CollectionNode) and not value.flow_style:
        last = value.value[-1]
        key, value = last if isinstance(value, yaml.MappingNode) else (last, last)
    start = key.end_mark.index
    end = max(value.end_mark.index, start)
    if not text[start:end].strip():  # "key:" without a value
        colon = re.compile(r"\s*:").match(text, start)
        return colon.end() if colon else start
    return start + len(text[start:end].rstrip())


def _line_end(text: str, index: int) -> int:
    newline = text.find("\n", index)
    return len(text) if newline == -1 else newline


def _insert(text: str, mapping: yaml.Node, key: str, value: Any) -> str:
    first_key = mapping.value[0][0]
    at = _line_end(text, _end(text, *mapping.value[-1]))
    return f"{text[:at]}\n{_dump(key, value, first_key.start_mark.column)}{text[at:] or chr(10)}"


def _remove(text: str, key: yaml.Node, value: yaml.Node) -> str:
    start = text.rfind("\n", 0, key.start_mark.index) + 1
    rest = text[:start] + text[_line_end(text, _end(text, key, value)) + 1:]
    # The last setting is gone: keep the file a mapping instead of nothing.
    return rest if yaml.compose(rest, Loader=yaml.SafeLoader) else f"{rest}{{}}\n"
