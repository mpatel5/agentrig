"""Tracing and session-level health checks.

Spans are standard OpenTelemetry. They always go to a local JSONL file (cheap,
greppable, and what `agentrig stats` reads), and to an OTLP collector as well
when OTEL_EXPORTER_OTLP_ENDPOINT is set and the OTLP exporter is installed.

Span tree per run:
    agent.run  (session.id, skill.name, skill.version, backend)
      agent.turn  (turn, tokens.input, tokens.output, tool_calls)
        tool.call  (tool.name, tool.ok, error.type)
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import StatusCode, Tracer


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            lines.append(
                json.dumps(
                    {
                        "name": s.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                        "start_ns": s.start_time,
                        "duration_ms": ((s.end_time or s.start_time) - s.start_time) / 1e6,
                        "status": s.status.status_code.name,
                        "attributes": dict(s.attributes or {}),
                    },
                    default=str,
                )
            )
        with self._lock, self.path.open("a") as f:
            f.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def setup_tracing(jsonl_path: str | Path, service_name: str = "agentrig") -> tuple[TracerProvider, Tracer]:
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jsonl_path)))
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        except ImportError:
            pass
    return provider, provider.get_tracer("agentrig")


def mark_error(span, exc_or_msg: BaseException | str) -> None:
    span.set_status(StatusCode.ERROR, str(exc_or_msg))


# -- health stats / alerting ----------------------------------------------------


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]


@dataclass
class ToolStats:
    calls: int
    errors: int
    p50_ms: float
    p95_ms: float

    @property
    def error_rate(self) -> float:
        return self.errors / self.calls if self.calls else 0.0


@dataclass
class Health:
    runs: int
    failed_runs: int
    run_p95_ms: float
    tools: dict[str, ToolStats]

    @property
    def run_failure_rate(self) -> float:
        return self.failed_runs / self.runs if self.runs else 0.0


def read_spans(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def health(spans: list[dict[str, Any]]) -> Health:
    runs = [s for s in spans if s["name"] == "agent.run"]
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in spans:
        if s["name"] == "tool.call":
            by_tool[s["attributes"].get("tool.name", "?")].append(s)
    tools = {
        name: ToolStats(
            calls=len(ss),
            errors=sum(1 for s in ss if not s["attributes"].get("tool.ok", False)),
            p50_ms=_pct([s["duration_ms"] for s in ss], 0.50),
            p95_ms=_pct([s["duration_ms"] for s in ss], 0.95),
        )
        for name, ss in sorted(by_tool.items())
    }
    return Health(
        runs=len(runs),
        failed_runs=sum(1 for s in runs if s["status"] == "ERROR"),
        run_p95_ms=_pct([s["duration_ms"] for s in runs], 0.95),
        tools=tools,
    )


def alerts(h: Health, max_tool_error_rate: float, max_tool_p95_ms: float, max_run_failure_rate: float) -> list[str]:
    out = []
    if h.run_failure_rate > max_run_failure_rate:
        out.append(f"run failure rate {h.run_failure_rate:.1%} > {max_run_failure_rate:.1%}")
    for name, t in h.tools.items():
        if t.error_rate > max_tool_error_rate:
            out.append(f"tool {name}: error rate {t.error_rate:.1%} > {max_tool_error_rate:.1%}")
        if t.p95_ms > max_tool_p95_ms:
            out.append(f"tool {name}: p95 {t.p95_ms:.0f}ms > {max_tool_p95_ms:.0f}ms")
    return out
