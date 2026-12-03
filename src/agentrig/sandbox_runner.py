"""Entry point executed *inside* the sandbox. Stdlib only.

Protocol: JSON arguments on stdin, one JSON object on stdout:
    {"ok": true, "content": ...} or {"ok": false, "error": "..."}
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import socket
import sys


def _disable_network() -> None:
    """Defense in depth only. The isolation boundary is the container's --network none."""

    class _NoNetSocket(socket.socket):
        def __init__(self, family=-1, *args, **kwargs):
            if family in (socket.AF_INET, socket.AF_INET6, -1):
                raise PermissionError("network access is not granted to this tool")
            super().__init__(family, *args, **kwargs)

    socket.socket = _NoNetSocket  # type: ignore[misc]
    socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(  # type: ignore[assignment]
        PermissionError("network access is not granted to this tool")
    )


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, default=str))
    sys.stdout.flush()


def main(entrypoint: str) -> int:
    if os.environ.get("AGENTRIG_NO_NET") == "1":
        _disable_network()
    try:
        args = json.loads(sys.stdin.read() or "{}")
        module_name, func_name = entrypoint.split(":", 1)
        func = getattr(importlib.import_module(module_name), func_name)
        out = func(**args)
        if inspect.isawaitable(out):
            out = asyncio.run(out)
        _emit({"ok": True, "content": out})
    except MemoryError:
        _emit({"ok": False, "error": "MemoryError: tool exceeded its memory limit"})
    except Exception as exc:  # noqa: BLE001 - tool failures go back to the model
        _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0
