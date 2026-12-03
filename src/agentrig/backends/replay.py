"""Record / replay of model traffic, so evals run offline, fast and deterministically in CI.

A cassette is the ordered list of model responses for one eval case, each stored
with the fingerprint of the request that produced it.

Replay serves responses by turn index and compares fingerprints:
  * strict=True: any difference raises `CassetteMismatch` (prompt or tool output changed;
    re-record against a live model).
  * strict=False: replay continues and the turn is counted as drift. Tool-level checks
    in the eval still run against the *current* tool code, so a regression in a tool or
    the harness is caught even though the model's words are frozen.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..types import Message, ModelResponse, ToolSpec
from .base import ModelBackend, request_fingerprint


class CassetteMismatch(RuntimeError):
    pass


class CassetteExhausted(RuntimeError):
    pass


class RecordingBackend:
    def __init__(self, inner: ModelBackend, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self.name = f"record:{inner.name}"
        self.entries: list[dict] = []

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        resp = await self.inner.complete(system, messages, tools)
        self.entries.append(
            {"fingerprint": request_fingerprint(system, messages, tools), "response": resp.to_dict()}
        )
        return resp

    def save(self, meta: dict | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {"backend": self.inner.name, **(meta or {}), "turns": self.entries}
        self.path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")


class ReplayBackend:
    name = "replay"

    def __init__(self, path: str | Path, strict: bool = False) -> None:
        self.path = Path(path)
        data = json.loads(self.path.read_text())
        self.recorded_with = data.get("backend", "?")
        self.turns: list[dict] = data["turns"]
        self.strict = strict
        self.index = 0
        self.drift: list[int] = []

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        if self.index >= len(self.turns):
            raise CassetteExhausted(f"{self.path.name}: run asked for turn {self.index + 1}, cassette has {len(self.turns)}")
        entry = self.turns[self.index]
        if entry["fingerprint"] != request_fingerprint(system, messages, tools):
            if self.strict:
                raise CassetteMismatch(f"{self.path.name}: request changed at turn {self.index + 1}; re-record")
            self.drift.append(self.index + 1)
        self.index += 1
        return ModelResponse.from_dict(entry["response"])
