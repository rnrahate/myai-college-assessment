"""Worker-process helpers.

The Taskiq CLI owns the worker loop (`uv run taskiq worker workers.broker:broker`). This module
exposes process identity and graceful container cleanup for embedding/tests. The production
start command is documented in README.md / docs/DEPLOYMENT.md; shutdown waits for in-flight tasks
to finish (Taskiq graceful shutdown), and MongoDB leases make any interrupted job recoverable.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib

from workers.runtime import close_worker_container, get_worker_container, worker_identity

__all__ = ["close_worker_container", "get_worker_container", "register_shutdown_hook", "worker_identity"]


def register_shutdown_hook() -> None:
    """Best-effort cleanup of the worker container at interpreter exit."""

    def _cleanup() -> None:
        with contextlib.suppress(Exception):
            asyncio.run(close_worker_container())

    atexit.register(_cleanup)
