"""Skills: a directory with `skill.yaml` (instructions + tool declarations) and the
Python modules its tools live in. Skills are versioned so eval baselines can be
tied to the exact skill revision they were measured against.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .tools import ToolRegistry
from .types import ToolSpec


class SkillError(ValueError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    version: str
    description: str
    instructions: str
    tools: ToolRegistry
    root: Path

    @property
    def requested_secrets(self) -> set[str]:
        return {s for t in self.tools for s in t.secrets}


def load_skill(path: str | Path) -> Skill:
    root = Path(path).resolve()
    manifest = root / "skill.yaml"
    if not manifest.is_file():
        raise SkillError(f"no skill.yaml in {root}")
    data = yaml.safe_load(manifest.read_text()) or {}
    for key in ("name", "version", "instructions", "tools"):
        if key not in data:
            raise SkillError(f"{manifest}: missing '{key}'")
    tools = ToolRegistry()
    for t in data["tools"]:
        if ":" not in t.get("entrypoint", ""):
            raise SkillError(f"{manifest}: tool '{t.get('name')}' needs entrypoint 'module:function'")
        tools.add(
            ToolSpec(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("input_schema", {"type": "object", "properties": {}}),
                entrypoint=t["entrypoint"],
                secrets=tuple(t.get("secrets", [])),
                network=bool(t.get("network", False)),
                timeout_s=float(t.get("timeout_s", 10)),
            )
        )
    return Skill(
        name=data["name"],
        version=str(data["version"]),
        description=data.get("description", ""),
        instructions=data["instructions"].strip(),
        tools=tools,
        root=root,
    )


def discover(skills_dir: str | Path) -> dict[str, Skill]:
    out: dict[str, Skill] = {}
    for manifest in sorted(Path(skills_dir).glob("*/skill.yaml")):
        skill = load_skill(manifest.parent)
        if skill.name in out:
            raise SkillError(f"duplicate skill name: {skill.name}")
        out[skill.name] = skill
    return out
