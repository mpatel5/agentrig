"""Durable session store: an append-only event log in SQLite.

Every step of a run is an event (user message, model response, tool started,
tool finished, final). Conversation state is never stored separately; it is
rebuilt from the log. That makes crash recovery a replay: completed tool calls
are reused from their `tool_finished` events, and only calls that started but
never finished are executed again.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Message, ModelResponse, ToolCall, ToolResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    skill TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    ts REAL NOT NULL,
    PRIMARY KEY (session_id, seq)
);
"""


@dataclass
class Event:
    seq: int
    type: str
    payload: dict[str, Any]
    ts: float


@dataclass
class SessionState:
    """Conversation rebuilt from the event log."""

    messages: list[Message] = field(default_factory=list)
    pending_calls: list[ToolCall] = field(default_factory=list)  # from the last model turn, not all finished
    finished: dict[str, ToolResult] = field(default_factory=dict)  # call_id -> result, for pending_calls
    final_text: str | None = None
    turns: int = 0


class SessionStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        if str(path) != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    # -- sync core (run in a worker thread from async callers) ---------------

    def _create(self, skill: str) -> str:
        sid = uuid.uuid4().hex
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions (id, skill, status, created_at, updated_at) VALUES (?, ?, 'running', ?, ?)",
                (sid, skill, now, now),
            )
        return sid

    def _append(self, session_id: str, type_: str, payload: dict[str, Any]) -> int:
        now = time.time()
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                (seq,) = self._db.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE session_id = ?", (session_id,)
                ).fetchone()
                self._db.execute(
                    "INSERT INTO events (session_id, seq, type, payload, ts) VALUES (?, ?, ?, ?, ?)",
                    (session_id, seq, type_, json.dumps(payload, default=str), now),
                )
                self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return seq

    def _set_status(self, session_id: str, status: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE sessions SET status = ?, updated_at = ? WHERE id = ?", (status, time.time(), session_id)
            )

    def events(self, session_id: str) -> list[Event]:
        with self._lock:
            rows = self._db.execute(
                "SELECT seq, type, payload, ts FROM events WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
        return [Event(seq, t, json.loads(p), ts) for seq, t, p, ts in rows]

    def session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, skill, status, created_at, updated_at FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(zip(("id", "skill", "status", "created_at", "updated_at"), row, strict=False)) if row else None

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, skill, status, created_at, updated_at FROM sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(zip(("id", "skill", "status", "created_at", "updated_at"), r, strict=False)) for r in rows]

    # -- async API ------------------------------------------------------------

    async def create(self, skill: str) -> str:
        return await asyncio.to_thread(self._create, skill)

    async def append(self, session_id: str, type_: str, payload: dict[str, Any]) -> int:
        return await asyncio.to_thread(self._append, session_id, type_, payload)

    async def set_status(self, session_id: str, status: str) -> None:
        await asyncio.to_thread(self._set_status, session_id, status)

    async def load(self, session_id: str) -> SessionState:
        return rebuild(await asyncio.to_thread(self.events, session_id))

    def close(self) -> None:
        with self._lock:
            self._db.close()


def rebuild(events: list[Event]) -> SessionState:
    state = SessionState()

    def flush_tools() -> None:
        if state.pending_calls and all(c.id in state.finished for c in state.pending_calls):
            results = [state.finished[c.id] for c in state.pending_calls]
            state.messages.append(Message("tool", tool_results=results))
            state.pending_calls, state.finished = [], {}

    for ev in events:
        if ev.type == "user_message":
            state.messages.append(Message("user", text=ev.payload["text"]))
        elif ev.type == "model_response":
            resp = ModelResponse.from_dict(ev.payload)
            state.messages.append(Message("assistant", text=resp.text, tool_calls=resp.tool_calls))
            state.pending_calls, state.finished = list(resp.tool_calls), {}
            state.turns += 1
        elif ev.type == "tool_finished":
            result = ToolResult.from_dict(ev.payload)
            state.finished[result.call_id] = result
            flush_tools()
        elif ev.type == "final":
            state.final_text = ev.payload["text"]
    return state
