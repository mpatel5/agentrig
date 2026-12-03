"""Core value types shared by the runtime, backends, session store and evals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolCall:
        return cls(id=d["id"], name=d["name"], arguments=dict(d["arguments"]))


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolResult:
        return cls(**d)


@dataclass
class Message:
    role: Role
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            # duration is run-specific noise; leave it out of anything we fingerprint
            "tool_results": [
                {k: v for k, v in r.to_dict().items() if k != "duration_ms"}
                for r in self.tool_results
            ],
        }


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "stop_reason": self.stop_reason,
            "usage": dict(self.usage),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelResponse:
        return cls(
            text=d.get("text", ""),
            tool_calls=[ToolCall.from_dict(c) for c in d.get("tool_calls", [])],
            stop_reason=d.get("stop_reason", "end_turn"),
            usage=dict(d.get("usage", {})),
        )


@dataclass(frozen=True)
class ToolSpec:
    """Declaration of a tool: schema for the model, plus what it may touch at runtime."""

    name: str
    description: str
    input_schema: dict[str, Any]
    entrypoint: str  # "module:function", importable from the skill directory
    secrets: tuple[str, ...] = ()
    network: bool = False
    timeout_s: float = 10.0

    def model_view(self) -> dict[str, Any]:
        """What the model sees. Capabilities and entrypoints stay on the harness side."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
