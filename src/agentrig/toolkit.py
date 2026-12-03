"""Helpers for tool authors. Imported inside the sandbox, so stdlib only."""

from __future__ import annotations

import os

from .secrets import ENV_PREFIX


class SecretUnavailable(RuntimeError):
    pass


def secret(name: str) -> str:
    """Read a secret granted to this tool. Raises if the broker did not grant it."""
    try:
        return os.environ[f"{ENV_PREFIX}{name}"]
    except KeyError:
        raise SecretUnavailable(f"secret '{name}' was not granted to this tool") from None
