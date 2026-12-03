import json

import pytest

from agentrig.agent import Agent, MaxTurnsExceeded
from agentrig.backends import ReferenceBackend
from agentrig.secrets import SecretBroker
from agentrig.types import ModelResponse, ToolCall, ToolResult


class Scripted:
    """Backend that returns canned responses, for driving specific paths."""

    name = "scripted"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.seen = []

    async def complete(self, system, messages, tools):
        self.seen.append(messages[-1])
        return self.responses.pop(0)


def call(tool_name, cid="c1", **args):
    return ModelResponse("", [ToolCall(cid, tool_name, args)], "tool_use")


def final(text="done"):
    return ModelResponse(text, [], "end_turn", {"input_tokens": 10, "output_tokens": 5})


async def test_reference_end_to_end(skill, sandbox, store, silent_tracer):
    agent = Agent(ReferenceBackend(), skill, sandbox, store, tracer=silent_tracer)
    r = await agent.run("Check the interaction between Coumadin and Diflucan.")
    out = json.loads(r.final_text)
    assert out["severity"] == "major" and out["drug_a"] == "warfarin"
    assert [t.name for t in r.tool_results] == ["normalize_drug", "normalize_drug", "lookup_interaction"]
    assert store.session(r.session_id)["status"] == "completed"


async def test_unknown_tool_is_reported_to_model(skill, sandbox, store, silent_tracer):
    backend = Scripted(call("rm_rf"), final())
    r = await Agent(backend, skill, sandbox, store, tracer=silent_tracer).run("hi")
    assert not r.tool_results[0].ok and "UnknownTool" in r.tool_results[0].error
    assert backend.seen[-1].role == "tool"  # the model saw the error and could recover


async def test_bad_arguments_never_reach_tool(skill, sandbox, store, silent_tracer):
    backend = Scripted(call("normalize_drug", name=123), final())
    r = await Agent(backend, skill, sandbox, store, tracer=silent_tracer).run("hi")
    assert "InvalidArguments" in r.tool_results[0].error


async def test_capability_denied_without_policy(skill, sandbox, store, silent_tracer):
    broker = SecretBroker({"LICENSED_DATA_TOKEN": "tok-SUPERSECRET-42"}, policy={})
    backend = Scripted(call("licensed_monograph", generic="warfarin"), final())
    r = await Agent(backend, skill, sandbox, store, broker=broker, tracer=silent_tracer).run("hi")
    assert "CapabilityDenied" in r.tool_results[0].error


async def test_granted_secret_is_redacted_everywhere(skill, sandbox, store, broker, silent_tracer):
    leaky = ModelResponse("the token is tok-SUPERSECRET-42", [], "end_turn")
    backend = Scripted(call("licensed_monograph", generic="warfarin"), leaky)
    r = await Agent(backend, skill, sandbox, store, broker=broker, tracer=silent_tracer).run(
        "my token is tok-SUPERSECRET-42"
    )
    assert r.tool_results[0].ok and r.tool_results[0].content["source"] == "licensed"
    assert "tok-SUPERSECRET-42" not in r.final_text
    log = json.dumps([e.payload for e in store.events(r.session_id)])
    assert "tok-SUPERSECRET-42" not in log and "[REDACTED:LICENSED_DATA_TOKEN]" in log


async def test_parallel_tool_calls_preserve_order(skill, sandbox, store, silent_tracer):
    calls = [ToolCall(f"c{i}", "normalize_drug", {"name": n}) for i, n in enumerate(["Zocor", "Biaxin", "Plavix"])]
    backend = Scripted(ModelResponse("", calls, "tool_use"), final())
    r = await Agent(backend, skill, sandbox, store, tracer=silent_tracer, max_parallel_tools=2).run("hi")
    assert [t.content["generic"] for t in r.tool_results] == ["simvastatin", "clarithromycin", "clopidogrel"]


async def test_max_turns_marks_session_failed(skill, sandbox, store, silent_tracer):
    backend = Scripted(*[call("normalize_drug", cid=f"c{i}", name="Zocor") for i in range(5)])
    agent = Agent(backend, skill, sandbox, store, tracer=silent_tracer, max_turns=3)
    with pytest.raises(MaxTurnsExceeded):
        await agent.run("loop forever")
    assert store.list_sessions()[0]["status"] == "failed"


async def test_usage_is_accumulated(skill, sandbox, store, silent_tracer):
    r = await Agent(Scripted(final()), skill, sandbox, store, tracer=silent_tracer).run("hi")
    assert r.usage == {"input_tokens": 10, "output_tokens": 5}


class WorkerCrash(BaseException):
    """Stands in for the process dying: not an Exception, so no error handler runs."""


class CountingSandbox:
    """Wraps a real sandbox; can be told to crash the process on a given tool call."""

    def __init__(self, inner, crash_on=None):
        self.inner, self.crash_on, self.calls = inner, crash_on, []

    async def run(self, tool, call_id, args, env, root) -> ToolResult:
        self.calls.append(call_id)
        if call_id == self.crash_on:
            raise WorkerCrash("simulated worker crash")
        return await self.inner.run(tool, call_id, args, env, root)


async def test_resume_after_crash_reuses_finished_tools(skill, sandbox, store, silent_tracer):
    calls = [ToolCall("a", "normalize_drug", {"name": "Coumadin"}), ToolCall("b", "normalize_drug", {"name": "Diflucan"})]
    first = Scripted(ModelResponse("", calls, "tool_use"))
    crashing = CountingSandbox(sandbox, crash_on="b")
    agent = Agent(first, skill, crashing, store, tracer=silent_tracer, max_parallel_tools=1)
    with pytest.raises(WorkerCrash):
        await agent.run("Check the interaction between Coumadin and Diflucan.")
    sid = store.list_sessions()[0]["id"]
    assert store.session(sid)["status"] == "running"  # died without cleanup
    state = await store.load(sid)
    assert set(state.finished) == {"a"} and [c.id for c in state.pending_calls] == ["a", "b"]

    # new process: same store, working sandbox, the model picks up where it left off
    healthy = CountingSandbox(sandbox)
    resumed = Agent(ReferenceBackend(), skill, healthy, store, tracer=silent_tracer)
    r = await resumed.resume(sid)
    assert "a" not in healthy.calls  # finished before the crash: not run again
    assert healthy.calls[0] == "b"
    assert json.loads(r.final_text)["severity"] == "major"
    assert store.session(sid)["status"] == "completed"


async def test_resume_completed_session_is_noop(skill, sandbox, store, silent_tracer):
    agent = Agent(ReferenceBackend(), skill, sandbox, store, tracer=silent_tracer)
    r1 = await agent.run("Check the interaction between Zocor and Biaxin.")
    r2 = await agent.resume(r1.session_id)
    assert r2.final_text == r1.final_text
