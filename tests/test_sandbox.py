import os
import sys
import textwrap

import pytest

from agentrig.sandbox import DockerSandbox
from agentrig.types import ToolSpec


@pytest.fixture
def probe_dir(tmp_path):
    (tmp_path / "probe.py").write_text(
        textwrap.dedent(
            """
            import os, socket, time

            def env():
                return sorted(os.environ)

            def sleep(seconds):
                time.sleep(seconds)
                return "woke"

            def boom():
                raise RuntimeError("tool blew up")

            def hog():
                blocks = [bytearray(64 * 1024 * 1024) for _ in range(64)]  # 4 GiB
                return len(blocks)

            def net():
                socket.create_connection(("example.com", 80), timeout=1)
                return "connected"

            def echo(**kwargs):
                return kwargs

            def crash():
                os._exit(3)

            async def async_tool(x):
                return x * 2
            """
        )
    )
    return tmp_path


def spec(fn, timeout=5.0, network=False):
    return ToolSpec(fn, "", {}, f"probe:{fn}", timeout_s=timeout, network=network)


async def test_runs_tool_and_returns_json(sandbox, probe_dir):
    r = await sandbox.run(spec("echo"), "c1", {"a": 1, "b": [2]}, {}, probe_dir)
    assert r.ok and r.content == {"a": 1, "b": [2]}


async def test_async_tool(sandbox, probe_dir):
    r = await sandbox.run(spec("async_tool"), "c1", {"x": 21}, {}, probe_dir)
    assert r.ok and r.content == 42


async def test_environment_is_scrubbed(sandbox, probe_dir, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak")
    r = await sandbox.run(spec("env"), "c1", {}, {"AGENTRIG_SECRET_OK": "v"}, probe_dir)
    assert r.ok
    assert "AWS_SECRET_ACCESS_KEY" not in r.content
    assert "AGENTRIG_SECRET_OK" in r.content
    # the OS may add its own variables at exec (macOS adds __CF_USER_TEXT_ENCODING); none come from the parent
    from_parent = {k for k in r.content if not k.startswith("__CF_")}
    assert from_parent <= {"PATH", "HOME", "LANG", "LC_CTYPE", "AGENTRIG_SECRET_OK", "AGENTRIG_NO_NET"}


async def test_tool_exception_becomes_error_result(sandbox, probe_dir):
    r = await sandbox.run(spec("boom"), "c1", {}, {}, probe_dir)
    assert not r.ok and "RuntimeError: tool blew up" in r.error


async def test_hard_crash_becomes_error_result(sandbox, probe_dir):
    r = await sandbox.run(spec("crash"), "c1", {}, {}, probe_dir)
    assert not r.ok and "tool process failed" in r.error


async def test_timeout_kills_tool(sandbox, probe_dir):
    r = await sandbox.run(spec("sleep", timeout=0.5), "c1", {"seconds": 30}, {}, probe_dir)
    assert not r.ok and "timeout" in r.error
    assert r.duration_ms < 5000


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is only enforced on Linux")
async def test_memory_limit(sandbox, probe_dir):
    r = await sandbox.run(spec("hog"), "c1", {}, {}, probe_dir)
    assert not r.ok and "MemoryError" in r.error


async def test_network_blocked_unless_declared(sandbox, probe_dir):
    r = await sandbox.run(spec("net"), "c1", {}, {}, probe_dir)
    assert not r.ok and "network access is not granted" in r.error


def test_docker_command_isolation_flags(tmp_path):
    cmd = DockerSandbox().command(spec("echo"), {"AGENTRIG_SECRET_TOKEN": "s3cret-value"}, tmp_path, "n1")
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges"):
        assert flag in joined
    assert cmd[cmd.index("--user") + 1].split(":")[0] != "0"  # never root in the container
    assert "s3cret-value" not in joined  # secrets travel via the CLI's env, never argv
    assert "-e AGENTRIG_SECRET_TOKEN" in joined


def test_docker_command_allows_network_when_declared(tmp_path):
    cmd = DockerSandbox().command(spec("echo", network=True), {}, tmp_path, "n1")
    assert cmd[cmd.index("--network") + 1] == "bridge"
    assert "AGENTRIG_NO_NET=1" not in cmd


@pytest.mark.skipif(os.system("docker info >/dev/null 2>&1") != 0, reason="docker daemon not available")
async def test_docker_end_to_end(probe_dir):
    r = await DockerSandbox().run(spec("echo", timeout=30), "c1", {"a": 1}, {}, probe_dir)
    assert r.ok and r.content == {"a": 1}
