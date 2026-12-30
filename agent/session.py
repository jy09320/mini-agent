"""Session storage: isolation first, persistence optional.

Each session owns its message history, compaction summary and todo list.
A single lock guards the store dict; a per-session lock serialises turns
within one session while different sessions run concurrently. In
production this maps directly to Redis (one key per session + TTL) or a
database row; the interface would stay the same.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Message


@dataclass
class Session:
    id: str
    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    todos: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "messages": [m.to_dict() for m in self.messages],
            "summary": self.summary,
            "todos": self.todos,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        return cls(
            id=data["id"],
            messages=[Message.from_dict(m) for m in data.get("messages", [])],
            summary=data.get("summary", ""),
            todos=data.get("todos", []),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
        )


class SessionStore:
    """In-memory store with optional JSON-file persistence."""

    def __init__(self, persist_path: str | Path | None = None):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for item in raw:
                session = Session.from_dict(item)
                self._sessions[session.id] = session

    def get_or_create(self, session_id: str | None = None) -> Session:
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            session = Session(id=session_id or uuid.uuid4().hex[:12])
            self._sessions[session.id] = session
            return session

    def save(self, session: Session) -> None:
        session.updated_at = time.time()
        if not self._persist_path:
            return
        with self._lock:
            data = [s.to_dict() for s in self._sessions.values()]
            tmp = self._persist_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            tmp.replace(self._persist_path)  # atomic rename, no torn writes

    def __len__(self) -> int:
        return len(self._sessions)
