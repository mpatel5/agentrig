from .base import BackendError, ModelBackend, request_fingerprint
from .reference import ReferenceBackend
from .replay import CassetteExhausted, CassetteMismatch, RecordingBackend, ReplayBackend


def make_backend(name: str, model: str | None = None) -> ModelBackend:
    if name == "reference":
        return ReferenceBackend()
    if name == "anthropic":
        from .anthropic_backend import AnthropicBackend

        return AnthropicBackend(model=model)
    raise ValueError(f"unknown backend: {name}")


__all__ = [
    "BackendError",
    "CassetteExhausted",
    "CassetteMismatch",
    "ModelBackend",
    "RecordingBackend",
    "ReferenceBackend",
    "ReplayBackend",
    "make_backend",
    "request_fingerprint",
]
