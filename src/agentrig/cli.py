"""Command line: run a skill, run/record evals with a CI gate, inspect sessions, check health."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

from .agent import Agent
from .backends import make_backend
from .sandbox import DockerSandbox, SubprocessSandbox
from .secrets import SecretBroker
from .session import SessionStore
from .skills import discover
from .telemetry import alerts, health, read_spans, setup_tracing


def _load_policy(path: str | None) -> dict[str, list[str]]:
    if not path or not Path(path).exists():
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def _sandbox(name: str):
    return DockerSandbox() if name == "docker" else SubprocessSandbox()


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--skills-dir", default="skills")
    p.add_argument("--policy", default="policy.yaml", help="skill -> granted secret names")
    p.add_argument("--sandbox", choices=["subprocess", "docker"], default="subprocess")
    p.add_argument("--traces", default=".agentrig/traces.jsonl")


def _short(obj, limit: int = 110) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_steps(events, out=sys.stdout) -> None:
    """Print a session's event log as a readable back-and-forth."""
    turn = 0
    for ev in events:
        p = ev.payload
        if ev.type == "user_message":
            print(f"\nYOU ASKED\n  {p['text']}", file=out)
        elif ev.type == "model_response":
            turn += 1
            if p["tool_calls"]:
                print(f"\nMODEL (turn {turn}) asks agentrig to run:", file=out)
                for c in p["tool_calls"]:
                    args = ", ".join(f"{k}={v!r}" for k, v in c["arguments"].items())
                    print(f"  - {c['name']}({args})", file=out)
            else:
                print(f"\nMODEL (turn {turn}) gives its final answer:\n  {_short(p['text'], 400)}", file=out)
        elif ev.type == "tool_finished":
            if p["ok"]:
                print(f"  agentrig ran {p['name']} in the sandbox ({p['duration_ms']:.0f} ms) -> {_short(p['content'])}", file=out)
            else:
                print(f"  agentrig refused/failed {p['name']}: {_short(p['error'])}", file=out)


def cmd_run(a: argparse.Namespace) -> int:
    skill = discover(a.skills_dir)[a.skill]
    provider, tracer = setup_tracing(a.traces)
    store = SessionStore(a.db)
    broker = SecretBroker.from_env(_load_policy(a.policy))
    agent = Agent(make_backend(a.backend, a.model), skill, _sandbox(a.sandbox), store, broker, tracer, max_turns=a.max_turns)
    try:
        result = asyncio.run(agent.resume(a.resume) if a.resume else agent.run(a.input))
    finally:
        provider.shutdown()
    if a.show_steps:
        print_steps(store.events(result.session_id))
        print()
    else:
        print(result.final_text)
    print(f"\nsession {result.session_id} · {result.turns} turns · {len(result.tool_results)} tool calls", file=sys.stderr)
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .evals import baseline_from, gate, load_suite, run_suite

    suite = load_suite(a.suite)
    skill = discover(a.skills_dir)[suite.skill]
    mode = "record" if a.record else ("live" if a.live else "replay")
    live = make_backend(a.backend, a.model) if mode != "replay" else None
    provider, tracer = setup_tracing(a.traces)
    broker = SecretBroker.from_env(_load_policy(a.policy))
    report = asyncio.run(
        run_suite(suite, skill, _sandbox(a.sandbox), mode, Path(a.cassettes), live, broker, a.strict, tracer)
    )
    provider.shutdown()

    for c in report.cases:
        mark = "PASS" if c.passed else "FAIL"
        drift = f"  (drift at turn {c.drift_turns})" if c.drift_turns else ""
        print(f"{mark}  {c.id:<38} {c.turns} turns  {c.duration_ms:7.0f}ms{drift}")
        for ch in c.checks:
            if not ch.passed:
                print(f"        x {ch.name}: {ch.detail}")
        if c.error:
            print(f"        x error: {c.error}")
    print(f"\n{skill.name} v{skill.version} · mode={mode} · pass rate {report.pass_rate:.1%} ({len(report.cases)} cases)")
    if report.drifted:
        print(f"drift: {len(report.drifted)} case(s) sent requests that differ from their cassettes; re-record with --record")

    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    if a.update_baseline:
        Path(a.baseline).write_text(json.dumps(baseline_from(report), indent=2) + "\n")
        print(f"baseline written to {a.baseline}")
        return 0
    if a.gate:
        if not Path(a.baseline).exists():
            print(f"gate: no baseline at {a.baseline}", file=sys.stderr)
            return 2
        g = gate(report, json.loads(Path(a.baseline).read_text()), a.tolerance)
        if g.fixes:
            print(f"gate: newly passing: {', '.join(g.fixes)}")
        if g.new_cases:
            print(f"gate: new cases (not gated): {', '.join(g.new_cases)}")
        if not g.ok:
            print(
                f"gate: FAILED. regressions: {', '.join(g.regressions) or 'none'}; "
                f"pass rate {g.current_rate:.1%} vs baseline {g.baseline_rate:.1%}",
                file=sys.stderr,
            )
            return 1
        print("gate: ok")
    return 0


def cmd_sessions(a: argparse.Namespace) -> int:
    store = SessionStore(a.db)
    if a.session_id:
        events = store.events(a.session_id)
        if a.raw:
            for ev in events:
                print(f"{ev.seq:>3} {ev.type:<15} {json.dumps(ev.payload)[:160]}")
        else:
            print_steps(events)
    else:
        for s in store.list_sessions(a.limit):
            print(f"{s['id']}  {s['skill']:<12} {s['status']}")
    return 0


def cmd_stats(a: argparse.Namespace) -> int:
    h = health(read_spans(a.traces))
    print(f"runs: {h.runs}  failed: {h.failed_runs} ({h.run_failure_rate:.1%})  run p95: {h.run_p95_ms:.0f}ms")
    for name, t in h.tools.items():
        print(f"  {name:<22} calls {t.calls:>4}  errors {t.error_rate:6.1%}  p50 {t.p50_ms:6.0f}ms  p95 {t.p95_ms:6.0f}ms")
    found = alerts(h, a.max_tool_error_rate, a.max_tool_p95_ms, a.max_run_failure_rate)
    for msg in found:
        print(f"ALERT {msg}", file=sys.stderr)
    return 1 if found else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentrig")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a skill once (or resume a session)")
    _common(r)
    r.add_argument("skill")
    r.add_argument("input", nargs="?", default="")
    r.add_argument("--backend", choices=["anthropic", "reference"], default="anthropic")
    r.add_argument("--model")
    r.add_argument("--db", default=".agentrig/sessions.db")
    r.add_argument("--resume", metavar="SESSION_ID")
    r.add_argument("--max-turns", type=int, default=8)
    r.add_argument("--show-steps", action="store_true", help="print each step of the back-and-forth")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="run an eval suite (offline replay by default)")
    _common(e)
    e.add_argument("suite")
    e.add_argument("--cassettes", default="evals/cassettes")
    e.add_argument("--baseline", default="evals/baseline.json")
    e.add_argument("--record", action="store_true", help="call the live backend and write cassettes")
    e.add_argument("--live", action="store_true", help="call the live backend without recording")
    e.add_argument("--backend", choices=["anthropic", "reference"], default="anthropic")
    e.add_argument("--model")
    e.add_argument("--strict", action="store_true", help="fail cases whose requests drifted from the cassette")
    e.add_argument("--gate", action="store_true", help="exit 1 on regression against the baseline")
    e.add_argument("--tolerance", type=float, default=0.0)
    e.add_argument("--update-baseline", action="store_true")
    e.add_argument("--report", help="write a JSON report here")
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("sessions", help="list sessions or show one session's event log")
    s.add_argument("session_id", nargs="?")
    s.add_argument("--db", default=".agentrig/sessions.db")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--raw", action="store_true", help="print raw events instead of readable steps")
    s.set_defaults(func=cmd_sessions)

    st = sub.add_parser("stats", help="tool/run health from traces; exit 1 if an alert fires")
    st.add_argument("--traces", default=".agentrig/traces.jsonl")
    st.add_argument("--max-tool-error-rate", type=float, default=0.05)
    st.add_argument("--max-tool-p95-ms", type=float, default=2000)
    st.add_argument("--max-run-failure-rate", type=float, default=0.02)
    st.set_defaults(func=cmd_stats)

    a = ap.parse_args(argv)
    if a.cmd == "run" and not a.input and not a.resume:
        ap.error("run needs an input or --resume")
    if a.cmd in ("run",):
        Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
