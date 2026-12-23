"""Small async Redis helper used for progress wake-ups and health checks.

Redis Streams (Taskiq broker) carry job dispatch; Redis pub/sub is only an optional
low-latency wake-up signal for SSE listeners. Losing Redis never loses state: jobs and
progress events are durable in MongoDB and reconciled by the scheduler.
"""

from __future__ import annotations

import contextlib
from typing import Any


class ProgressBus:
    def __init__(self, url: str) -> None:
        self.url = url
        self._client: Any | None = None

    def _get(self) -> Any:
        if self._client is None:
            from redis import asyncio as aioredis

            self._client = aioredis.from_url(
                self.url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    async def publish(self, channel: str, payload: str) -> int:
        return int(await self._get().publish(channel, payload))

    async def ping(self) -> bool:
        return bool(await self._get().ping())

    async def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None
