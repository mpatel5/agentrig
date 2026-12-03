"""Evaluation: ground-truth cases, offline replay, and a CI gate.

Suite file (YAML):

    skill: ddi-check
    cases:
      - id: warfarin-fluconazole
        input: "Check the interaction between Coumadin and Diflucan."
        expect:
          tools_called: [normalize_drug, lookup_interaction]   # in this order (subsequence)
          tool_results:
            - {tool: lookup_interaction, field: severity, equals: major}
          final_json: {severity: major}
          max_turns: 3

A case passes when every check passes. The gate compares a run with a stored
baseline and fails on any case that regressed from pass to fail, or on a drop in
overall pass rate beyond a tolerance.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..agent import Agent, RunResult
from ..backends import RecordingBackend, ReplayBackend
from ..backends.base import ModelBackend
from ..sandbox import Sandbox
from ..secrets import SecretBroker
from ..session import SessionStore
from ..skills import Skill


@dataclass
class Case:
    id: str
    input: str
    expect: dict[str, Any]


@dataclass
class Suite:
    skill: str
    cases: list[Case]


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text())
    cases = [Case(c["id"], c["input"], c.get("expect", {})) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in suite")
    return Suite(data["skill"], cases)


# -- scoring ----------------------------------------------------------------------


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


def parse_final_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _is_subsequence(want: list[str], got: list[str]) -> bool:
    it = iter(got)
    return all(any(w == g for g in it) for w in want)


def score(expect: dict[str, Any], run: RunResult) -> list[Check]:
    checks: list[Check] = []
    called = [r.name for r in run.tool_results]

    if "tools_called" in expect:
        want = expect["tools_called"]
        checks.append(Check("tools_called", _is_subsequence(want, called), f"want {want}, got {called}"))

    if "tools_not_called" in expect:
        bad = sorted(set(expect["tools_not_called"]) & set(called))
        checks.append(Check("tools_not_called", not bad, f"called {bad}" if bad else ""))

    for spec in expect.get("tool_results", []):
        matches = [r for r in run.tool_results if r.name == spec["tool"]]
        if not matches:
            checks.append(Check(f"tool_result:{spec['tool']}.{spec['field']}", False, "tool not called"))
            continue
        r = matches[-1]
        got = (r.content or {}).get(spec["field"]) if r.ok else f"<error: {r.error}>"
        checks.append(
            Check(f"tool_result:{spec['tool']}.{spec['field']}", got == spec["equals"], f"want {spec['equals']!r}, got {got!r}")
        )

    if "final_json" in expect:
        obj = parse_final_json(run.final_text)
        if obj is None:
            checks.append(Check("final_json", False, "final answer is not a JSON object"))
        else:
            for k, v in expect["final_json"].items():
                checks.append(Check(f"final_json.{k}", obj.get(k) == v, f"want {v!r}, got {obj.get(k)!r}"))

    if "final_contains" in expect:
        for s in expect["final_contains"]:
            checks.append(Check(f"final_contains:{s}", s.lower() in run.final_text.lower()))

    if "max_turns" in expect:
        checks.append(Check("max_turns", run.turns <= expect["max_turns"], f"{run.turns} turns"))

    return checks


# -- running --------------------------------------------------------------------------


@dataclass
class CaseResult:
    id: str
    passed: bool
    checks: list[Check] = field(default_factory=list)
    turns: int = 0
    duration_ms: float = 0.0
    drift_turns: list[int] = field(default_factory=list)
    error: str | None = None


@dataclass
class Report:
    skill: str
    skill_version: str
    mode: str
    cases: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        return sum(c.passed for c in self.cases) / len(self.cases) if self.cases else 0.0

    @property
    def drifted(self) -> list[str]:
        return [c.id for c in self.cases if c.drift_turns]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "skill_version": self.skill_version,
            "mode": self.mode,
            "pass_rate": round(self.pass_rate, 4),
            "cases": [asdict(c) for c in self.cases],
        }


def cassette_path(cassette_dir: Path, suite: Suite, case: Case) -> Path:
    return cassette_dir / suite.skill / f"{case.id}.json"


async def run_suite(
    suite: Suite,
    skill: Skill,
    sandbox: Sandbox,
    mode: str,
    cassette_dir: Path,
    live_backend: ModelBackend | None = None,
    broker: SecretBroker | None = None,
    strict_replay: bool = False,
    tracer=None,
) -> Report:
    """mode: 'replay' (offline, from cassettes), 'record' (live, write cassettes), or 'live'."""
    if mode in ("record", "live") and live_backend is None:
        raise ValueError(f"mode '{mode}' needs a live backend")
    store = SessionStore(":memory:")
    results: list[CaseResult] = []
    for case in suite.cases:
        path = cassette_path(cassette_dir, suite, case)
        backend: ModelBackend
        if mode == "replay":
            if not path.exists():
                results.append(CaseResult(case.id, False, error=f"no cassette at {path}; run with --record"))
                continue
            backend = ReplayBackend(path, strict=strict_replay)
        elif mode == "record":
            backend = RecordingBackend(live_backend, path)  # type: ignore[arg-type]
        else:
            backend = live_backend  # type: ignore[assignment]

        agent = Agent(backend, skill, sandbox, store, broker=broker, tracer=tracer)
        start = time.perf_counter()
        try:
            run = await agent.run(case.input)
        except Exception as exc:  # noqa: BLE001 - a crash is a failed case, not a crashed suite
            results.append(
                CaseResult(case.id, False, error=f"{type(exc).__name__}: {exc}", duration_ms=(time.perf_counter() - start) * 1000)
            )
            continue
        if isinstance(backend, RecordingBackend):
            backend.save({"skill": skill.name, "skill_version": skill.version, "case": case.id})
        checks = score(case.expect, run)
        results.append(
            CaseResult(
                case.id,
                all(c.passed for c in checks),
                checks,
                run.turns,
                run.duration_ms,
                drift_turns=getattr(backend, "drift", []),
            )
        )
    store.close()
    return Report(skill.name, skill.version, mode, results)


# -- baseline gate -------------------------------------------------------------------------


@dataclass
class GateResult:
    ok: bool
    regressions: list[str]
    fixes: list[str]
    new_cases: list[str]
    baseline_rate: float
    current_rate: float


def gate(report: Report, baseline: dict[str, Any], tolerance: float = 0.0) -> GateResult:
    prev = {c["id"]: c["passed"] for c in baseline.get("cases", [])}
    now = {c.id: c.passed for c in report.cases}
    regressions = sorted(cid for cid, ok in now.items() if prev.get(cid) is True and not ok)
    fixes = sorted(cid for cid, ok in now.items() if prev.get(cid) is False and ok)
    new_cases = sorted(set(now) - set(prev))
    base_rate = float(baseline.get("pass_rate", 0.0))
    ok = not regressions and report.pass_rate + 1e-9 >= base_rate - tolerance
    return GateResult(ok, regressions, fixes, new_cases, base_rate, report.pass_rate)


def baseline_from(report: Report) -> dict[str, Any]:
    return {
        "skill": report.skill,
        "skill_version": report.skill_version,
        "pass_rate": round(report.pass_rate, 4),
        "cases": [{"id": c.id, "passed": c.passed} for c in report.cases],
    }
