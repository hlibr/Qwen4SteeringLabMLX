"""Small bridge between HTTP handlers and the uvicorn server lifecycle."""

from __future__ import annotations

import asyncio
import threading
from typing import Any


class ServerControl:
    """Request a clean server shutdown so the CLI can re-exec with new settings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._server: Any | None = None
        self._scheduled = False
        self.restart_requested = False
        self.reason: str | None = None

    def attach_server(self, server: Any) -> None:
        with self._lock:
            self._server = server

    def request_restart(self, reason: str = "webui") -> bool:
        with self._lock:
            server = self._server
            if self._scheduled:
                return True
            if server is None:
                return False
            self._scheduled = True
            self.restart_requested = True
            self.reason = reason

        loop = asyncio.get_running_loop()

        def initiate_shutdown() -> None:
            server.should_exit = True

            def force_shutdown() -> None:
                server.force_exit = True

            # Give the HTTP response time to flush; if graceful shutdown is
            # still waiting on a streaming connection, force it after 2s.
            loop.call_later(2.0, force_shutdown)

        loop.call_later(0.5, initiate_shutdown)
        return True
