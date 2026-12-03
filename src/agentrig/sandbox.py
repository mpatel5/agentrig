"""Sandboxed tool execution.

`SubprocessSandbox` gives each call a fresh interpreter in isolated mode (-I), an
empty temp working directory, a scrubbed environment (only the secrets the broker
granted), rlimits on CPU / memory / open files, a wall-clock timeout that kills
the whole process group, and an output cap. It does not isolate the network or
filesystem at the kernel level; it is the fast default for trusted, first-party
tools and for local development.

`DockerSandbox` is the isolation boundary for anything else: no network unless the
tool declares it, read-only root filesystem, dropped capabilities, no-new-privileges,
an unprivileged user, and pid/memory/CPU limits.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .types import ToolResult, ToolSpec

PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # directory containing `agentrig/`
MAX_OUTPUT_BYTES = 256 * 1024


class Sandbox(Protocol):
    async def run(
        self, tool: ToolSpec, call_id: str, args: dict[str, Any], env: dict[str, str], skill_root: Path
    ) -> ToolResult: ...


def _bootstrap(paths: list[str]) -> str:
    # -I ignores PYTHONPATH and the script dir, so put exactly the paths we want on sys.path
    return (
        "import sys; sys.path[:0] = " + json.dumps(paths) + "; "
        "from agentrig.sandbox_runner import main; sys.exit(main(sys.argv[1]))"
    )


def _parse_output(tool: ToolSpec, call_id: str, stdout: bytes, stderr: bytes, rc: int | None, ms: float) -> ToolResult:
    if len(stdout) > MAX_OUTPUT_BYTES:
        return ToolResult(call_id, tool.name, False, error=f"output exceeded {MAX_OUTPUT_BYTES} bytes", duration_ms=ms)
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        tail = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit code {rc}"]
        return ToolResult(call_id, tool.name, False, error=f"tool process failed: {tail[0]}", duration_ms=ms)
    if payload.get("ok"):
        return ToolResult(call_id, tool.name, True, content=payload.get("content"), duration_ms=ms)
    return ToolResult(call_id, tool.name, False, error=payload.get("error", "unknown error"), duration_ms=ms)


@dataclass
class SubprocessSandbox:
    memory_mb: int = 512
    max_open_files: int = 256

    def _limits(self, cpu_seconds: int):
        def apply() -> None:
            import resource

            os.setsid()  # own process group, so a timeout can kill children too
            for limit, value in (
                (resource.RLIMIT_CPU, cpu_seconds),
                (resource.RLIMIT_AS, self.memory_mb * 1024 * 1024),  # not enforced on macOS
                (resource.RLIMIT_NOFILE, self.max_open_files),
                (resource.RLIMIT_CORE, 0),
            ):
                with contextlib.suppress(ValueError, OSError):
                    resource.setrlimit(limit, (value, value))

        return apply

    async def run(
        self, tool: ToolSpec, call_id: str, args: dict[str, Any], env: dict[str, str], skill_root: Path
    ) -> ToolResult:
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="agentrig-") as workdir:
            child_env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "LANG": "C.UTF-8", **env}
            if not tool.network:
                child_env["AGENTRIG_NO_NET"] = "1"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-c", _bootstrap([str(PACKAGE_ROOT), str(skill_root)]), tool.entrypoint,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=child_env,
                cwd=workdir,
                preexec_fn=self._limits(int(tool.timeout_s) + 1),
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(json.dumps(args).encode()), timeout=tool.timeout_s
                )
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
                ms = (time.perf_counter() - start) * 1000
                return ToolResult(call_id, tool.name, False, error=f"timeout after {tool.timeout_s}s", duration_ms=ms)
        ms = (time.perf_counter() - start) * 1000
        return _parse_output(tool, call_id, stdout, stderr, proc.returncode, ms)


@dataclass
class DockerSandbox:
    image: str = "python:3.12-slim"
    memory_mb: int = 256
    pids_limit: int = 64
    cpus: float = 1.0
    docker_bin: str = "docker"
    # Run as the caller's own non-root uid so the container can read the code it mounts
    # (e.g. 0700 temp dirs); if the harness itself runs as root, drop to nobody.
    user: str | None = None

    def _user(self) -> str:
        if self.user:
            return self.user
        uid, gid = os.getuid(), os.getgid()
        return "65534:65534" if uid == 0 else f"{uid}:{gid}"

    def command(self, tool: ToolSpec, env: dict[str, str], skill_root: Path, name: str) -> list[str]:
        cmd = [
            self.docker_bin, "run", "--rm", "-i", "--name", name,
            "--network", "bridge" if tool.network else "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=16m",
            "--memory", f"{self.memory_mb}m", "--pids-limit", str(self.pids_limit), "--cpus", str(self.cpus),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", self._user(), "--workdir", "/tmp",
            "-v", f"{PACKAGE_ROOT}:/opt/agentrig:ro",
            "-v", f"{skill_root}:/opt/skill:ro",
        ]
        if not tool.network:
            cmd += ["-e", "AGENTRIG_NO_NET=1"]
        # `-e NAME` with no value copies it from the docker CLI's own environment,
        # so secret values never appear in argv / `ps` output.
        for var in sorted(env):
            cmd += ["-e", var]
        cmd += [self.image, "python", "-I", "-c", _bootstrap(["/opt/agentrig", "/opt/skill"]), tool.entrypoint]
        return cmd

    async def run(
        self, tool: ToolSpec, call_id: str, args: dict[str, Any], env: dict[str, str], skill_root: Path
    ) -> ToolResult:
        start = time.perf_counter()
        name = f"agentrig-{uuid.uuid4().hex[:12]}"
        cli_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env}
        if "DOCKER_HOST" in os.environ:
            cli_env["DOCKER_HOST"] = os.environ["DOCKER_HOST"]
        proc = await asyncio.create_subprocess_exec(
            *self.command(tool, env, skill_root, name),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=cli_env,
        )
        try:
            # container start-up is part of the budget; allow a little headroom
            stdout, stderr = await asyncio.wait_for(proc.communicate(json.dumps(args).encode()), tool.timeout_s + 5)
        except TimeoutError:
            # killing the CLI does not stop the container; kill it by name
            killer = await asyncio.create_subprocess_exec(
                self.docker_bin, "kill", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            await killer.wait()
            proc.kill()
            await proc.wait()
            ms = (time.perf_counter() - start) * 1000
            return ToolResult(call_id, tool.name, False, error=f"timeout after {tool.timeout_s}s", duration_ms=ms)
        ms = (time.perf_counter() - start) * 1000
        return _parse_output(tool, call_id, stdout, stderr, proc.returncode, ms)
