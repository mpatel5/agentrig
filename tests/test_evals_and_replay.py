import json
import shutil
from pathlib import Path

import pytest

from agentrig.agent import Agent, RunResult
from agentrig.backends import CassetteMismatch, RecordingBackend, ReferenceBackend, ReplayBackend
from agentrig.cli import main
from agentrig.evals import Case, Suite, gate, load_suite, run_suite, score
from agentrig.skills import load_skill
from agentrig.types import ToolResult

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "evals" / "ddi_check.yaml"
CASSETTES = ROOT / "evals" / "cassettes"
BASELINE = json.loads((ROOT / "evals" / "baseline.json").read_text())


async def test_record_then_strict_replay_is_identical(skill, sandbox, store, silent_tracer, tmp_path):
    q = "Check the interaction between Zocor and Biaxin."
    rec = RecordingBackend(ReferenceBackend(), tmp_path / "c.json")
    live = await Agent(rec, skill, sandbox, store, tracer=silent_tracer).run(q)
    rec.save()
    replay = ReplayBackend(tmp_path / "c.json", strict=True)
    again = await Agent(replay, skill, sandbox, store, tracer=silent_tracer).run(q)
    assert again.final_text == live.final_text and replay.drift == []


async def test_strict_replay_detects_prompt_change(skill, sandbox, store, silent_tracer, tmp_path):
    rec = RecordingBackend(ReferenceBackend(), tmp_path / "c.json")
    await Agent(rec, skill, sandbox, store, tracer=silent_tracer).run("Check the interaction between Zocor and Biaxin.")
    rec.save()
    with pytest.raises(CassetteMismatch):
        await Agent(ReplayBackend(tmp_path / "c.json", strict=True), skill, sandbox, store, tracer=silent_tracer).run(
            "Check the interaction between Zocor and Cipro."
        )


async def test_bundled_suite_passes_and_gate_is_green(skill, sandbox):
    report = await run_suite(load_suite(SUITE), skill, sandbox, "replay", CASSETTES, strict_replay=True)
    assert report.pass_rate == 1.0 and report.drifted == []
    assert gate(report, BASELINE).ok


async def test_gate_catches_tool_regression(skill_copy, sandbox):
    """Downgrade one interaction in the data; replay keeps the model's words but the gate must fail."""
    data = skill_copy / "data" / "interactions.json"
    rows = json.loads(data.read_text())
    for r in rows:
        if r["drug_a"] == "warfarin":
            r["severity"] = "moderate"
    data.write_text(json.dumps(rows))

    report = await run_suite(load_suite(SUITE), load_skill(skill_copy), sandbox, "replay", CASSETTES)
    g = gate(report, BASELINE)
    assert not g.ok and g.regressions == ["warfarin-fluconazole-brands"]
    assert "warfarin-fluconazole-brands" in report.drifted  # tool output changed, so the request changed too


async def test_gate_catches_prompt_change_in_strict_mode(skill_copy, sandbox):
    manifest = skill_copy / "skill.yaml"
    manifest.write_text(manifest.read_text().replace("Never state a severity", "Do not state a severity"))
    report = await run_suite(load_suite(SUITE), load_skill(skill_copy), sandbox, "replay", CASSETTES, strict_replay=True)
    assert report.pass_rate == 0.0
    assert all("CassetteMismatch" in (c.error or "") for c in report.cases)
    assert not gate(report, BASELINE).ok


async def test_missing_cassette_fails_case(skill, sandbox, tmp_path):
    shutil.copytree(CASSETTES, tmp_path / "cas")
    (tmp_path / "cas" / "ddi-check" / "no-interaction.json").unlink()
    report = await run_suite(load_suite(SUITE), skill, sandbox, "replay", tmp_path / "cas")
    failed = [c for c in report.cases if not c.passed]
    assert [c.id for c in failed] == ["no-interaction"] and "--record" in failed[0].error


def _run(final_text, results):
    return RunResult("s", final_text, 3, results)


def test_scorers():
    res = [
        ToolResult("1", "normalize_drug", True, {"generic": "x"}),
        ToolResult("2", "lookup_interaction", True, {"severity": "major"}),
    ]
    checks = score(
        {
            "tools_called": ["normalize_drug", "lookup_interaction"],
            "tools_not_called": ["licensed_monograph"],
            "tool_results": [{"tool": "lookup_interaction", "field": "severity", "equals": "major"}],
            "final_json": {"severity": "major"},
            "final_contains": ["MAJOR"],
            "max_turns": 3,
        },
        _run('Here you go: {"severity": "major"}', res),
    )
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_scorer_rejects_non_json_and_wrong_order():
    res = [ToolResult("2", "lookup_interaction", True, {}), ToolResult("1", "normalize_drug", True, {})]
    checks = {c.name: c for c in score({"tools_called": ["normalize_drug", "lookup_interaction"], "final_json": {"a": 1}}, _run("no json", res))}
    assert not checks["tools_called"].passed and not checks["final_json"].passed


def test_gate_tolerance_and_new_cases():
    from agentrig.evals import CaseResult, Report

    rep = Report("s", "1", "replay", [CaseResult("a", True), CaseResult("b", False), CaseResult("new", True)])
    base = {"pass_rate": 0.7, "cases": [{"id": "a", "passed": True}, {"id": "b", "passed": False}]}
    g = gate(rep, base)
    assert not g.ok and g.regressions == [] and g.new_cases == ["new"]  # 66.7% < 70%
    assert gate(rep, base, tolerance=0.05).ok


def test_suite_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("skill: x\ncases:\n  - {id: a, input: q}\n  - {id: a, input: q}\n")
    with pytest.raises(ValueError):
        load_suite(p)


def test_cli_gate_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    traces = str(tmp_path / "t.jsonl")
    assert main(["eval", str(SUITE), "--gate", "--strict", "--traces", traces]) == 0
    bad = tmp_path / "baseline.json"
    bad.write_text(json.dumps({"pass_rate": 1.0, "cases": [{"id": "ghost", "passed": True}]}))
    assert main(["eval", str(SUITE), "--gate", "--baseline", str(bad), "--traces", traces]) == 0  # ghost: not run, not a regression
    assert main(["stats", "--traces", traces]) == 0
    assert main(["stats", "--traces", traces, "--max-tool-p95-ms", "0.001"]) == 1


_ = (Case, Suite)  # re-exported names used by suite authors
