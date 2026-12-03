from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider

from agentrig.sandbox import SubprocessSandbox
from agentrig.secrets import SecretBroker
from agentrig.session import SessionStore
from agentrig.skills import load_skill
from agentrig.telemetry import setup_tracing

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / "skills" / "ddi_check"


@pytest.fixture
def skill():
    return load_skill(SKILL_DIR)


@pytest.fixture
def skill_copy(tmp_path):
    """A writable copy of the skill, for tests that inject regressions."""
    dst = tmp_path / "ddi_check"
    shutil.copytree(SKILL_DIR, dst)
    return dst


@pytest.fixture
def sandbox():
    return SubprocessSandbox()


@pytest.fixture
def store():
    s = SessionStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def broker():
    return SecretBroker({"LICENSED_DATA_TOKEN": "tok-SUPERSECRET-42"}, {"ddi-check": ["LICENSED_DATA_TOKEN"]})


@pytest.fixture
def tracing(tmp_path):
    provider, tracer = setup_tracing(tmp_path / "traces.jsonl")
    yield tracer, tmp_path / "traces.jsonl"
    provider.shutdown()


@pytest.fixture
def silent_tracer():
    return TracerProvider().get_tracer("test")
