"""Live backend over the Anthropic Messages API, with retry on transient errors.

The model id is required (AGENTRIG_MODEL or --model) so a model upgrade is always
an explicit change that the eval gate sees.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from typing import Any

from ..types import Message, ModelResponse, ToolCall, ToolSpec
from .base import BackendError


def to_api_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls]
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": json.dumps(r.content if r.ok else {"error": r.error}, default=str),
                            "is_error": not r.ok,
                        }
                        for r in m.tool_results
                    ],
                }
            )
    return out


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int = 1024, max_retries: int = 4, client: Any = None):
        self.model = model or os.environ.get("AGENTRIG_MODEL")
        if not self.model:
            raise BackendError("set AGENTRIG_MODEL (or pass --model) to choose the model explicitly")
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic()
        self._client = client

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        import anthropic

        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system,
                    messages=to_api_messages(messages),
                    tools=[t.model_view() for t in tools],
                    temperature=0,
                )
                break
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as exc:
                if attempt == self.max_retries:
                    raise BackendError(f"model call failed after {attempt + 1} attempts: {exc}") from exc
                await asyncio.sleep(delay + random.uniform(0, delay / 2))
                delay = min(delay * 2, 20)
            except anthropic.APIStatusError as exc:
                raise BackendError(f"model call rejected: {exc}") from exc

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return ModelResponse(
            text=text,
            tool_calls=calls,
            stop_reason=resp.stop_reason or "end_turn",
            usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
        )
