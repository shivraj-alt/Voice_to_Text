"""Tracks active live-transcription sessions for health/metrics reporting."""
from __future__ import annotations

import threading


class SessionManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._active: set[str] = set()

    def register(self, session_id: str) -> None:
        with self._lock:
            self._active.add(session_id)

    def unregister(self, session_id: str) -> None:
        with self._lock:
            self._active.discard(session_id)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)


_manager = SessionManager()


def get_session_manager() -> SessionManager:
    return _manager
