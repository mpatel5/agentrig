# agentrig

[![ci](https://github.com/mpatel5/agentrig/actions/workflows/ci.yml/badge.svg)](https://github.com/mpatel5/agentrig/actions/workflows/ci.yml)

A small, production-shaped agent harness: versioned **skills**, **sandboxed** tool execution with **credential isolation**, a **durable** event-sourced session store with crash recovery, **OpenTelemetry** tracing with health alerts, and an **offline replay eval gate** that runs in CI.

It is about 1,800 lines of runtime code plus 50 tests. The goal is not breadth. The goal is that each layer does the one thing a production harness needs from it, and has a test proving it.

```
                ┌──────────── skill.yaml (instructions + tool declarations, versioned)
                ▼
user ──► Agent loop ──► ModelBackend ──► live API │ record │ replay (cassettes)
            │  ▲
            │  └─ results (redacted) ◄──┐
            ▼                           │
       validate args ─► SecretBroker ─► Sandbox ─► tool process
            │           (policy grant)   (subprocess w/ rlimits │ docker, no network)
            ▼
     SessionStore (SQLite, append-only events)      OTel spans ─► JSONL │ OTLP
```

## Quick start

```bash
pip install -e ".[dev]"

# run the example skill (no API key needed with the reference policy)
agentrig run ddi-check "Check the interaction between Coumadin and Diflucan." --backend reference

# same thing against a live model; the model id is always explicit
export ANTHROPIC_API_KEY=...  AGENTRIG_MODEL=<model-id>
agentrig run ddi-check "Can I take Viagra with Nitrostat?"

agentrig sessions                 # list sessions
agentrig sessions <id>            # the event log for one session
agentrig stats                    # per-tool error rate and latency from traces; exit 1 on alert
agentrig eval evals/ddi_check.yaml --gate   # offline eval + regression gate (what CI runs)
pytest -q
```

## What each layer does

**Skills** (`skills/<name>/skill.yaml`). Instructions, a version, and tool declarations: JSON schema for the model, plus an `entrypoint`, `timeout_s`, `network`, and `secrets` that only the harness sees. You can add a skill without touching the runtime. The eval report records the skill version it ran against.

**Tool calls.** Arguments are validated against the schema before any tool code runs. Unknown tools, invalid arguments and denied capabilities come back to the model as readable errors so it can correct itself. Independent calls in one turn run concurrently under a semaphore, and results keep the call order.

**Sandbox.** `SubprocessSandbox` (default) starts a fresh `python -I` per call. Each call gets an empty temp working directory, an environment with nothing but `PATH`/`HOME`/`LANG` and the secrets it was granted, CPU/memory/file-descriptor rlimits, a wall-clock timeout that kills the whole process group, and an output cap. `DockerSandbox` is the real isolation boundary. It runs with `--network none` unless the tool declares network access, a read-only root filesystem, `--cap-drop ALL`, `no-new-privileges`, a non-root user (your own uid, so it can read the mounted code; `nobody` if the harness runs as root), and pid/memory/CPU limits. A timed-out container is killed by name. The subprocess sandbox's network block is defense in depth, not a boundary; use Docker for untrusted tools.

**Credential isolation** (`secrets.py`). A tool receives a secret only if it declares it *and* operator policy (`policy.yaml`) grants that secret to the tool's skill. Secrets reach the tool through environment variables, never argv. In Docker, `-e NAME` with no value keeps values out of `ps`. Every tool result, error and model message is redacted before it is stored, traced or sent back to the model. A test confirms a granted token appears nowhere in the session log, even when the user and the model both echo it.

**Durable sessions** (`session.py`). Each run is an append-only event log in SQLite (WAL): `user_message`, `model_response`, `tool_started`, `tool_finished`, `final`. Conversation state is rebuilt from the log, never stored separately. `Agent.resume(session_id)` after a crash reuses every tool call that finished and re-runs only the ones that didn't. The test kills a run between two parallel tool calls and shows the finished one is not executed again.

**Observability** (`telemetry.py`). There is one `agent.run` span per session, with an `agent.turn` child per model call (tokens, tool-call count) and a `tool.call` child per tool (name, ok, error type). Spans always go to `.agentrig/traces.jsonl`, and also to an OTLP collector when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. `agentrig stats` reports run failure rate and per-tool error rate and p50/p95 latency from the traces, and exits non-zero when a threshold is crossed, so it can drive an alert.

**Evals and the CI gate** (`evals/`). A suite is a list of ground-truth cases with checks:

```yaml
- id: warfarin-fluconazole-brands
  input: "Check the interaction between Coumadin and Diflucan."
  expect:
    tools_called: [normalize_drug, normalize_drug, lookup_interaction]
    tool_results: [{tool: lookup_interaction, field: severity, equals: major}]
    final_json: {severity: major, drug_a: warfarin, drug_b: fluconazole}
    max_turns: 3
```

`--record` runs the suite against a live backend and saves each case's model traffic as a cassette. CI replays the cassettes offline (no key, no cost, deterministic) against the current harness, skills and tools, then compares the results with `evals/baseline.json`. The gate fails when any case regresses from pass to fail or the pass rate drops.

The replay design separates two kinds of change:

| Change | What replay does | How it's caught |
|---|---|---|
| Tool, data or harness bug | Model's recorded words are served, but tool checks run against current code | `tool_results` checks fail → gate fails |
| Prompt / skill instructions / model upgrade | Request fingerprint no longer matches cassette | Reported as drift; `--strict` fails the case. Re-record and review the diff |

Example: downgrading one row of the interaction table makes the gate fail with:

```
FAIL  warfarin-fluconazole-brands   3 turns   198ms  (drift at turn [3])
        x tool_result:lookup_interaction.severity: want 'major', got 'moderate'
gate: FAILED. regressions: warfarin-fluconazole-brands; pass rate 92.3% vs baseline 100.0%
```

## The example skill: `ddi-check`

The skill checks two medications for a drug-drug interaction. It normalizes brand names to generics, looks the pair up in a curated table, and answers in a fixed JSON shape. Its design rule comes from clinical decision support: **the table is the system of record, and the model routes and explains but never originates a severity.** The eval suite checks that rule directly. Every severity in the final answer must match what `lookup_interaction` returned. An unrecognized drug must stop the run before any lookup. A tool that needs licensed data must not be called when it isn't needed.

The interaction table is a small illustrative sample for exercising the harness. It is not a clinical reference.

## About the bundled cassettes

The cassettes in `evals/cassettes/` were recorded from `ReferenceBackend`, a deterministic rule-based policy that follows the skill instructions. It is **not a model**. It is there so the whole pipeline (sandbox, sessions, tracing, replay, gate) runs and is testable without an API key. To evaluate a real model:

```bash
export ANTHROPIC_API_KEY=...  AGENTRIG_MODEL=<model-id>
agentrig eval evals/ddi_check.yaml --record      # live run, writes cassettes
agentrig eval evals/ddi_check.yaml --update-baseline
git diff evals/                                  # review what changed before committing
```

## Layout

```
src/agentrig/
  agent.py            agent loop, parallel tool execution, resume
  types.py            Message / ToolCall / ToolResult / ToolSpec
  tools.py            registry + argument validation
  skills.py           skill.yaml loader
  secrets.py          SecretBroker: policy grants + redaction
  sandbox.py          SubprocessSandbox, DockerSandbox
  sandbox_runner.py   runs inside the sandbox (stdlib only)
  session.py          SQLite event log + state rebuild
  telemetry.py        OTel setup, JSONL exporter, health + alerts
  backends/           live API, record/replay, reference policy
  evals/              suites, scorers, runner, baseline gate
  cli.py
skills/ddi_check/     example skill (tools + data)
evals/                suite, cassettes, baseline
tests/                50 tests
```

## Limits and next steps

- Durable execution covers single-process crash recovery. Multi-worker execution would need a lease on each session (for example, a `claimed_by`/`lease_until` column) so two workers can't resume the same one.
- Tool calls are assumed idempotent only up to `tool_finished`. A tool with external side effects should take the call id as an idempotency key.
- The model backend retries transient errors with jittered backoff. It has no token-budget or cost limits yet.
- Metrics are derived from traces. A busy deployment would export OTel metrics directly.

## License

MIT
