"""Lazy, process-local worker runtime (container + identity).

Worker child processes are forked/spawned by the Taskiq CLI; the container is built on the first
task execution inside the running event loop (never at import time), so CLI argument parsing and
process supervision stay fast and no DB connections are inherited across forks.
"""

from __future__ import annotations

import asyncio
import os
import socket
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)

_container: Any | None = None
_lock: asyncio.Lock | None = None


def worker_identity() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


async def get_worker_container() -> Any:
    global _container, _lock
    if _container is not None:
        return _container
    if _lock is None:
        _lock = asyncio.Lock()
    async with _lock:
        if _container is not None:
            return _container
        settings = get_settings()
        configure_logging(settings.log_level, app_env=settings.app_env)
        from app.container import build_container

        container = build_container(settings)
        await container.startup()
        if not container.ready:
            raise RuntimeError(f"Worker container is not ready: {container.container_error or 'database unavailable'}")
        _container = container
        logger.info(
            "worker_runtime_ready",
            worker=worker_identity(),
            database=settings.mongodb_database,
            ai_mode=settings.ai_mode,
            dispatch_mode=settings.dispatch_mode,
        )
        return container


async def close_worker_container() -> None:
    global _container
    if _container is not None:
        c = _container
        _container = None
        await c.shutdown()


def reset_worker_runtime() -> None:
    """Test helper."""
    global _container, _lock
    _container = None
    _lock = None
