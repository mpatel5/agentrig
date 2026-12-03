"""Tool registry and argument validation.

Validation is a deliberately small JSON-Schema subset (object / required / typed
properties / enum / additionalProperties). Bad arguments become a tool error the
model can read and correct, instead of reaching tool code.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .types import ToolSpec


class ToolArgumentError(ValueError):
    pass


class UnknownToolError(KeyError):
    pass


_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _check_type(path: str, value: Any, expected: str) -> None:
    allowed = _TYPES.get(expected)
    if allowed is None:
        return
    # bool is a subclass of int; don't let True pass as an integer
    if expected in ("integer", "number") and isinstance(value, bool):
        raise ToolArgumentError(f"{path}: expected {expected}, got boolean")
    if not isinstance(value, allowed):
        raise ToolArgumentError(f"{path}: expected {expected}, got {type(value).__name__}")


def validate_args(schema: dict[str, Any], args: Any) -> None:
    _check_type("arguments", args, "object")
    props: dict[str, Any] = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            raise ToolArgumentError(f"missing required argument '{name}'")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(args) - set(props))
        if extra:
            raise ToolArgumentError(f"unexpected argument(s): {', '.join(extra)}")
    for name, value in args.items():
        spec = props.get(name)
        if not spec:
            continue
        if "type" in spec:
            _check_type(name, value, spec["type"])
        if "enum" in spec and value not in spec["enum"]:
            raise ToolArgumentError(f"{name}: must be one of {spec['enum']}")
        if spec.get("type") == "string" and "maxLength" in spec and len(value) > spec["maxLength"]:
            raise ToolArgumentError(f"{name}: longer than {spec['maxLength']} characters")


class ToolRegistry:
    def __init__(self, tools: Iterable[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for t in tools:
            self.add(t)

    def add(self, tool: ToolSpec) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name) from None

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
