"""Credential isolation.

Three rules:
  1. A tool receives only the secrets it declares *and* operator policy grants to
     its skill. Everything else is denied, and the denial is visible to the model
     as an error rather than as a silent empty value.
  2. Secret values never enter the model context or traces: every tool result and
     model message passes through `redact()` before it is stored or sent.
  3. Secrets reach tool processes through environment variables only (never argv),
     so they don't show up in process listings.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

from .types import ToolSpec

ENV_PREFIX = "AGENTRIG_SECRET_"


class CapabilityDenied(PermissionError):
    pass


class SecretBroker:
    def __init__(
        self,
        secrets: Mapping[str, str] | None = None,
        policy: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self._secrets = dict(secrets or {})
        self._policy = {skill: frozenset(names) for skill, names in (policy or {}).items()}

    @classmethod
    def from_env(
        cls, policy: Mapping[str, Iterable[str]] | None = None, environ: Mapping[str, str] | None = None
    ) -> SecretBroker:
        env = os.environ if environ is None else environ
        secrets = {k[len(ENV_PREFIX):]: v for k, v in env.items() if k.startswith(ENV_PREFIX)}
        return cls(secrets, policy)

    def grant(self, skill: str, tool: ToolSpec) -> dict[str, str]:
        """Return the env vars to inject for this tool, or raise CapabilityDenied."""
        allowed = self._policy.get(skill, frozenset())
        denied = sorted(set(tool.secrets) - allowed)
        if denied:
            raise CapabilityDenied(
                f"tool '{tool.name}' requested {', '.join(denied)}, not granted to skill '{skill}'"
            )
        missing = sorted(n for n in tool.secrets if n not in self._secrets)
        if missing:
            raise CapabilityDenied(f"secret(s) not configured: {', '.join(missing)}")
        return {f"{ENV_PREFIX}{n}": self._secrets[n] for n in tool.secrets}

    def redact(self, text: str) -> str:
        # longest first so a secret that contains another is replaced whole
        for name, value in sorted(self._secrets.items(), key=lambda kv: -len(kv[1])):
            if len(value) >= 4 and value in text:
                text = text.replace(value, f"[REDACTED:{name}]")
        return text
