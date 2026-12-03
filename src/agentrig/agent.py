"""The agent loop.

    model turn -> (parallel, sandboxed) tool calls -> model turn -> ... -> final answer

Each step is written to the session log *before* the next one starts, so a run that
dies mid-way can be resumed: `Agent.resume()` rebuilds the conversation and re-runs
only the tool calls that never finished.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

from opentelemetry import trace
from opentelemetry.trace import Tracer

from .backends.base import ModelBackend
from .sandbox import Sandbox
from .secrets import CapabilityDenied, SecretBroker
from .session import SessionState, SessionStore
from .skills import Skill
from .telemetry import mark_error
from .tools import ToolArgumentError, UnknownToolError, validate_args
from .types import Message, ToolCall, ToolResult


class MaxTurnsExceeded(RuntimeError):
    pass


@dataclass
class RunResult:
    session_id: str
    final_text: str
    turns: int
    tool_results: list[ToolResult] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    duration_ms: float = 0.0


class Agent:
    def __init__(
        self,
        backend: ModelBackend,
        skill: Skill,
        sandbox: Sandbox,
        store: SessionStore,
        broker: SecretBroker | None = None,
        tracer: Tracer | None = None,
        max_turns: int = 8,
        max_parallel_tools: int = 4,
    ) -> None:
        self.backend = backend
        self.skill = skill
        self.sandbox = sandbox
        self.store = store
        self.broker = broker or SecretBroker()
        self.tracer = tracer or trace.get_tracer("agentrig")
        self.max_turns = max_turns
        self._tool_slots = asyncio.Semaphore(max_parallel_tools)

    # -- public API -------------------------------------------------------------

    async def run(self, user_input: str) -> RunResult:
        session_id = await self.store.create(self.skill.name)
        text = self.broker.redact(user_input)
        await self.store.append(session_id, "user_message", {"text": text})
        state = SessionState(messages=[Message("user", text=text)])
        return await self._drive(session_id, state)

    async def resume(self, session_id: str) -> RunResult:
        state = await self.store.load(session_id)
        if state.final_text is not None:
            return RunResult(session_id, state.final_text, state.turns)
        return await self._drive(session_id, state)

    # -- loop -------------------------------------------------------------------

    async def _drive(self, session_id: str, state: SessionState) -> RunResult:
        start = time.perf_counter()
        all_results: list[ToolResult] = []
        usage: dict[str, int] = {}
        tools = list(self.skill.tools)
        with self.tracer.start_as_current_span("agent.run") as run_span:
            run_span.set_attributes(
                {
                    "session.id": session_id,
                    "skill.name": self.skill.name,
                    "skill.version": self.skill.version,
                    "backend": self.backend.name,
                }
            )
            try:
                # a resumed session may have a model turn whose tool calls didn't all finish
                if state.pending_calls:
                    results = await self._execute(session_id, state.pending_calls, done=state.finished)
                    state.messages.append(Message("tool", tool_results=results))
                    all_results += results

                turn = state.turns
                while True:
                    if turn >= self.max_turns:
                        raise MaxTurnsExceeded(f"no final answer after {self.max_turns} model turns")
                    turn += 1
                    with self.tracer.start_as_current_span("agent.turn") as turn_span:
                        resp = await self.backend.complete(self.skill.instructions, state.messages, tools)
                        resp.text = self.broker.redact(resp.text)
                        for k, v in resp.usage.items():
                            usage[k] = usage.get(k, 0) + v
                        turn_span.set_attributes(
                            {
                                "turn": turn,
                                "tool_calls": len(resp.tool_calls),
                                "tokens.input": resp.usage.get("input_tokens", 0),
                                "tokens.output": resp.usage.get("output_tokens", 0),
                            }
                        )
                        await self.store.append(session_id, "model_response", resp.to_dict())
                        state.messages.append(Message("assistant", text=resp.text, tool_calls=resp.tool_calls))

                        if not resp.tool_calls:
                            await self.store.append(session_id, "final", {"text": resp.text})
                            await self.store.set_status(session_id, "completed")
                            ms = (time.perf_counter() - start) * 1000
                            run_span.set_attribute("turns", turn)
                            return RunResult(session_id, resp.text, turn, all_results, usage, ms)

                        results = await self._execute(session_id, resp.tool_calls, done={})
                        state.messages.append(Message("tool", tool_results=results))
                        all_results += results
            except Exception as exc:
                mark_error(run_span, exc)
                run_span.set_attribute("error.type", type(exc).__name__)
                await self.store.set_status(session_id, "failed")
                raise

    # -- tools ------------------------------------------------------------------

    async def _execute(self, session_id: str, calls: list[ToolCall], done: dict[str, ToolResult]) -> list[ToolResult]:
        return list(await asyncio.gather(*(self._one(session_id, c, done.get(c.id)) for c in calls)))

    async def _one(self, session_id: str, call: ToolCall, previous: ToolResult | None) -> ToolResult:
        if previous is not None:  # finished before a crash: reuse, never run twice
            return previous
        async with self._tool_slots:
            with self.tracer.start_as_current_span("tool.call") as span:
                span.set_attributes({"tool.name": call.name, "tool.call_id": call.id})
                await self.store.append(session_id, "tool_started", call.to_dict())
                result = await self._invoke(call)
                if result.ok:
                    # secrets must not reach the model even if a tool echoes one back
                    result.content = json.loads(self.broker.redact(json.dumps(result.content, default=str)))
                else:
                    result.error = self.broker.redact(result.error or "")
                    mark_error(span, result.error)
                    span.set_attribute("error.type", (result.error or "").split(":", 1)[0])
                span.set_attribute("tool.ok", result.ok)
                await self.store.append(session_id, "tool_finished", result.to_dict())
                return result

    async def _invoke(self, call: ToolCall) -> ToolResult:
        try:
            tool = self.skill.tools.get(call.name)
            validate_args(tool.input_schema, call.arguments)
            env = self.broker.grant(self.skill.name, tool)
        except UnknownToolError:
            return ToolResult(call.id, call.name, False, error=f"UnknownTool: no tool named '{call.name}'")
        except ToolArgumentError as exc:
            return ToolResult(call.id, call.name, False, error=f"InvalidArguments: {exc}")
        except CapabilityDenied as exc:
            return ToolResult(call.id, call.name, False, error=f"CapabilityDenied: {exc}")
        return await self.sandbox.run(tool, call.id, call.arguments, env, self.skill.root)
