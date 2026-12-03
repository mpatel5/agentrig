import json

from agentrig.agent import Agent
from agentrig.backends import ReferenceBackend
from agentrig.session import SessionStore, rebuild
from agentrig.telemetry import alerts, health, read_spans
from agentrig.types import ModelResponse, ToolCall, ToolResult


async def test_event_log_round_trip(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    sid = await store.create("demo")
    await store.append(sid, "user_message", {"text": "hi"})
    resp = ModelResponse("", [ToolCall("a", "t", {}), ToolCall("b", "t", {})], "tool_use")
    await store.append(sid, "model_response", resp.to_dict())
    await store.append(sid, "tool_finished", ToolResult("a", "t", True, 1).to_dict())
    store.close()

    reopened = SessionStore(tmp_path / "s.db")  # durable across process restarts
    state = await reopened.load(sid)
    assert [m.role for m in state.messages] == ["user", "assistant"]
    assert [c.id for c in state.pending_calls] == ["a", "b"] and list(state.finished) == ["a"]
    assert [e.seq for e in reopened.events(sid)] == [1, 2, 3]


def test_rebuild_flushes_completed_tool_turns():
    from agentrig.session import Event

    evs = [
        Event(1, "user_message", {"text": "q"}, 0),
        Event(2, "model_response", ModelResponse("", [ToolCall("a", "t", {})]).to_dict(), 0),
        Event(3, "tool_started", ToolCall("a", "t", {}).to_dict(), 0),
        Event(4, "tool_finished", ToolResult("a", "t", True, 1).to_dict(), 0),
        Event(5, "model_response", ModelResponse("ok").to_dict(), 0),
        Event(6, "final", {"text": "ok"}, 0),
    ]
    s = rebuild(evs)
    assert [m.role for m in s.messages] == ["user", "assistant", "tool", "assistant"]
    assert s.pending_calls == [] and s.final_text == "ok" and s.turns == 2


async def test_spans_form_a_tree_with_tool_attributes(skill, sandbox, store, tracing):
    tracer, path = tracing
    await Agent(ReferenceBackend(), skill, sandbox, store, tracer=tracer).run("Check the interaction between Zocor and Biaxin.")
    spans = read_spans(path)
    by_name = {}
    for s in spans:
        by_name.setdefault(s["name"], []).append(s)
    run = by_name["agent.run"][0]
    assert run["attributes"]["skill.version"] == "1.0.0" and run["status"] == "UNSET"
    turn_ids = {s["span_id"] for s in by_name["agent.turn"]}
    assert all(s["parent_id"] == run["span_id"] for s in by_name["agent.turn"])
    assert all(s["parent_id"] in turn_ids for s in by_name["tool.call"])
    assert {s["attributes"]["tool.name"] for s in by_name["tool.call"]} == {"normalize_drug", "lookup_interaction"}


def test_health_and_alerts():
    spans = [
        {"name": "agent.run", "status": "UNSET", "duration_ms": 100, "attributes": {}},
        {"name": "agent.run", "status": "ERROR", "duration_ms": 300, "attributes": {}},
    ] + [
        {"name": "tool.call", "status": "UNSET", "duration_ms": d, "attributes": {"tool.name": "t", "tool.ok": ok}}
        for d, ok in [(10, True), (20, True), (30, True), (900, False)]
    ]
    h = health(spans)
    assert h.runs == 2 and h.run_failure_rate == 0.5
    assert h.tools["t"].error_rate == 0.25 and h.tools["t"].p95_ms == 900
    found = alerts(h, max_tool_error_rate=0.1, max_tool_p95_ms=500, max_run_failure_rate=0.1)
    assert len(found) == 3


def test_jsonl_is_valid_json(tmp_path):
    from agentrig.telemetry import setup_tracing

    provider, tracer = setup_tracing(tmp_path / "x.jsonl")
    with tracer.start_as_current_span("a"), tracer.start_as_current_span("b"):
        pass
    provider.shutdown()
    lines = (tmp_path / "x.jsonl").read_text().splitlines()
    assert [json.loads(line)["name"] for line in lines] == ["b", "a"]


async def test_print_steps_is_readable(skill, sandbox, store, silent_tracer):
    import io

    from agentrig.cli import print_steps

    r = await Agent(ReferenceBackend(), skill, sandbox, store, tracer=silent_tracer).run(
        "Check the interaction between Zocor and Biaxin."
    )
    buf = io.StringIO()
    print_steps(store.events(r.session_id), out=buf)
    text = buf.getvalue()
    assert "YOU ASKED" in text and "normalize_drug(name='Zocor')" in text
    assert "MODEL (turn 3) gives its final answer" in text and "contraindicated" in text
