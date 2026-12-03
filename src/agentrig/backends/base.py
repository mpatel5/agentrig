from __future__ import annotations

import hashlib
import json
from typing import Protocol

from ..types import Message, ModelResponse, ToolSpec


class BackendError(RuntimeError):
    """Retryable or fatal failure talking to a model backend."""


class ModelBackend(Protocol):
    name: str

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse: ...


def request_fingerprint(system: str, messages: list[Message], tools: list[ToolSpec]) -> str:
    """Stable hash of everything that determines a model request."""
    body = {
        "system": system,
        "messages": [m.to_dict() for m in messages],
        "tools": [t.model_view() for t in tools],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]
