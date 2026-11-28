"""One-shot approval prompts bridged to the desktop UI."""

from __future__ import annotations

import threading
import uuid
from typing import Callable


class ApprovalBroker:
    def __init__(self, emit: Callable[..., None], timeout: float = 90.0) -> None:
        self._emit = emit
        self._timeout = timeout
        self._lock = threading.RLock()
        self._pending: dict[str, tuple[threading.Event, dict]] = {}

    def request(self, title: str, details: str) -> bool:
        request_id = uuid.uuid4().hex
        event = threading.Event()
        answer = {"approved": False}
        with self._lock:
            self._pending[request_id] = (event, answer)
        self._emit("tool_approval_request", id=request_id, title=title, details=details)
        try:
            return event.wait(self._timeout) and bool(answer["approved"])
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def resolve(self, request_id: str, approved: bool) -> bool:
        with self._lock:
            item = self._pending.get(str(request_id))
            if item is None:
                return False
            event, answer = item
            answer["approved"] = bool(approved)
            event.set()
            return True
