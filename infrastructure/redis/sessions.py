"""Server-side browser UI sessions in Redis, behind an opaque sid (TTL-bound).

The Streamlit console survives page reloads without keeping JWTs in the browser:
after login the backend hands the frontend a random ``sid`` (32+ url-safe chars),
the frontend keeps only that sid in its URL, and the token bundle lives here with
a TTL. Losing Redis degrades to "please sign in again" - never to data loss
(same fail-soft rule as :class:`infrastructure.redis.bus.ProgressBus`).

Keys are ``ui_session:<sid>`` with a sliding expiration: every save and every
successful load re-arms the TTL. The TTL is derived from the refresh-token
lifetime, so a restored bundle can always be exchanged at ``POST /auth/refresh``.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

KEY_PREFIX = "ui_session:"


class UISessionStore:
    """Thin async Redis wrapper for UI session bundles (save/load/delete)."""

    def __init__(self, url: str, *, ttl_seconds: int) -> None:
        self.url = url
        self.ttl_seconds = max(60, int(ttl_seconds))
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

    @staticmethod
    def _key(sid: str) -> str:
        return f"{KEY_PREFIX}{sid}"

    async def save(self, sid: str, payload: dict[str, Any]) -> bool:
        """Store the bundle under ``sid`` with the TTL. Fail-soft: False on error."""
        if not sid:
            return False
        try:
            await self._get().setex(self._key(sid), self.ttl_seconds, json.dumps(payload))
            return True
        except Exception:
            return False

    async def load(self, sid: str) -> dict[str, Any] | None:
        """Return the bundle (sliding the TTL) or None if missing/expired/unavailable."""
        if not sid:
            return None
        try:
            client = self._get()
            raw = await client.get(self._key(sid))
            if not raw:
                return None
            await client.expire(self._key(sid), self.ttl_seconds)
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    async def delete(self, sid: str) -> bool:
        """Drop the bundle (logout). Fail-soft: False on error."""
        if not sid:
            return False
        try:
            await self._get().delete(self._key(sid))
            return True
        except Exception:
            return False

    async def close(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None
