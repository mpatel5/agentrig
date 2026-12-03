"""A deterministic, rule-based stand-in for a model, written for the `ddi-check` skill.

It is not a model. It exists so the harness, sandbox, session store and eval gate
can be exercised end to end with no API key, and so the bundled cassettes have a
reproducible source. It behaves the way the skill instructions ask a model to:

    turn 1: normalize both drug names (two tool calls in parallel)
    turn 2: look up the interaction between the normalized generics
    turn 3: answer with the JSON object
"""

from __future__ import annotations

import json
import re

from ..types import Message, ModelResponse, ToolCall, ToolSpec

_PATTERNS = [
    re.compile(r"between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s*[.?!]*$", re.IGNORECASE),
    re.compile(r"(?P<a>[\w\- ]+?)\s+(?:with|\+|and)\s+(?P<b>[\w\- ]+?)\s*[.?!]*$", re.IGNORECASE),
]
_LEADING = re.compile(r"^(?:can\s+i\s+take|is\s+it\s+safe\s+to\s+take|check|interaction:?)\s+", re.IGNORECASE)


def extract_pair(text: str) -> tuple[str, str] | None:
    line = text.strip().splitlines()[-1]
    for pat in _PATTERNS:
        m = pat.search(line)
        if m:
            a = _LEADING.sub("", m["a"]).strip(" ,:")
            return a, m["b"].strip(" ,:")
    return None


class ReferenceBackend:
    name = "reference"

    async def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        turn = sum(1 for m in messages if m.role == "assistant") + 1
        last = messages[-1]

        if last.role == "user":
            pair = extract_pair(last.text)
            if pair is None:
                return self._final({"error": "could not identify two drugs in the request"})
            calls = [ToolCall(f"call_{turn}_{i}", "normalize_drug", {"name": n}) for i, n in enumerate(pair)]
            return ModelResponse("", calls, stop_reason="tool_use")

        results = last.tool_results
        if results and results[0].name == "normalize_drug":
            failed = [r for r in results if not r.ok or not (r.content or {}).get("generic")]
            if failed:
                return self._final(
                    {"severity": "unknown", "mechanism": None, "recommendation": "Drug not recognized; verify the name with a pharmacist."}
                )
            a, b = (r.content["generic"] for r in results)
            call = ToolCall(f"call_{turn}_0", "lookup_interaction", {"drug_a": a, "drug_b": b})
            return ModelResponse("", [call], stop_reason="tool_use")

        if results and results[0].name == "lookup_interaction":
            r = results[0]
            if not r.ok:
                return self._final({"severity": "unknown", "mechanism": None, "recommendation": f"Lookup failed: {r.error}"})
            c = r.content
            return self._final(
                {
                    "drug_a": c["drug_a"],
                    "drug_b": c["drug_b"],
                    "severity": c["severity"],
                    "mechanism": c.get("mechanism"),
                    "recommendation": c.get("recommendation"),
                }
            )
        return self._final({"error": "unexpected state"})

    @staticmethod
    def _final(obj: dict) -> ModelResponse:
        return ModelResponse(json.dumps(obj, sort_keys=True), [], stop_reason="end_turn")
