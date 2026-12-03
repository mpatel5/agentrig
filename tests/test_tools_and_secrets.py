import pytest

from agentrig.secrets import CapabilityDenied, SecretBroker
from agentrig.tools import ToolArgumentError, ToolRegistry, validate_args
from agentrig.types import ToolSpec

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string", "maxLength": 5}, "n": {"type": "integer"}, "mode": {"enum": ["a", "b"]}},
    "required": ["name"],
    "additionalProperties": False,
}


def test_valid_args_pass():
    validate_args(SCHEMA, {"name": "abc", "n": 3, "mode": "a"})


@pytest.mark.parametrize(
    "args, msg",
    [
        ({}, "missing required"),
        ({"name": 1}, "expected string"),
        ({"name": "a", "n": True}, "got boolean"),
        ({"name": "a", "extra": 1}, "unexpected"),
        ({"name": "a", "mode": "c"}, "one of"),
        ({"name": "toolong"}, "longer than"),
        ("not-a-dict", "expected object"),
    ],
)
def test_invalid_args_rejected(args, msg):
    with pytest.raises(ToolArgumentError, match=msg):
        validate_args(SCHEMA, args)


def test_registry_rejects_duplicates():
    t = ToolSpec("x", "", {}, "m:f")
    with pytest.raises(ValueError):
        ToolRegistry([t, t])


def _tool(*secrets):
    return ToolSpec("t", "", {}, "m:f", secrets=secrets)


def test_grant_only_declared_and_allowed():
    b = SecretBroker({"A": "aaaa", "B": "bbbb"}, {"s": ["A", "B"]})
    assert b.grant("s", _tool("A")) == {"AGENTRIG_SECRET_A": "aaaa"}
    assert b.grant("s", _tool()) == {}


def test_grant_denied_when_policy_does_not_allow():
    b = SecretBroker({"A": "aaaa"}, {"other-skill": ["A"]})
    with pytest.raises(CapabilityDenied, match="not granted"):
        b.grant("s", _tool("A"))


def test_grant_denied_when_secret_missing():
    b = SecretBroker({}, {"s": ["A"]})
    with pytest.raises(CapabilityDenied, match="not configured"):
        b.grant("s", _tool("A"))


def test_redaction_longest_first():
    b = SecretBroker({"SHORT": "abcd", "LONG": "abcdefgh"})
    assert b.redact("x abcdefgh y abcd") == "x [REDACTED:LONG] y [REDACTED:SHORT]"


def test_from_env_reads_prefix_only():
    b = SecretBroker.from_env({"s": ["X"]}, environ={"AGENTRIG_SECRET_X": "xxxx", "HOME": "/h"})
    assert b.grant("s", _tool("X")) == {"AGENTRIG_SECRET_X": "xxxx"}
