"""Tools for the ddi-check skill. These run inside the sandbox."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from agentrig.toolkit import secret

DATA = Path(__file__).with_name("data")


@lru_cache(maxsize=1)
def _synonyms() -> dict[str, str]:
    raw = json.loads((DATA / "synonyms.json").read_text())
    table: dict[str, str] = {}
    for generic, names in raw.items():
        table[generic] = generic
        for n in names:
            table[n.lower()] = generic
    return table


@lru_cache(maxsize=1)
def _interactions() -> dict[frozenset[str], dict]:
    rows = json.loads((DATA / "interactions.json").read_text())
    return {frozenset((r["drug_a"], r["drug_b"])): r for r in rows}


def normalize_drug(name: str) -> dict:
    key = " ".join(name.lower().replace("®", "").split())
    generic = _synonyms().get(key)
    return {"input": name, "generic": generic, "recognized": generic is not None}


def lookup_interaction(drug_a: str, drug_b: str) -> dict:
    a, b = drug_a.lower().strip(), drug_b.lower().strip()
    known = set(_synonyms().values())
    unknown = [d for d in (a, b) if d not in known]
    if unknown:
        raise ValueError(f"not a generic name in the formulary: {', '.join(unknown)}")
    row = _interactions().get(frozenset((a, b)))
    if row is None:
        return {"drug_a": a, "drug_b": b, "severity": "none", "mechanism": None,
                "recommendation": "No interaction in the curated table."}
    return {"drug_a": a, "drug_b": b, "severity": row["severity"],
            "mechanism": row["mechanism"], "recommendation": row["recommendation"]}


def licensed_monograph(generic: str) -> dict:
    token = secret("LICENSED_DATA_TOKEN")  # raises if the broker didn't grant it
    return {"generic": generic, "source": "licensed", "token_suffix": token[-2:],
            "summary": f"Licensed monograph placeholder for {generic}."}
