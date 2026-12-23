"""In-process sliding-window rate limiter for login and API requests.

Single-instance guard (Redis-backed distributed limiting can replace the store without changing
middleware semantics). Login uses a stricter per-IP bucket; general API calls use a wider bucket.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.logging import current_request_id
from app.middleware.request_context import build_error_body

_LOGIN_PATHS = ("/api/v1/auth/login", "/api/v1/auth/refresh")


class InMemoryRateLimiter:
    def __init__(self, *, limit: int, window_seconds: float = 60.0, clock: Any = time.monotonic) -> None:
        self.limit = max(1, int(limit))
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, *, login_limit: int, api_limit: int, window_seconds: float = 60.0) -> None:
        super().__init__(app)
        self.login_limiter = InMemoryRateLimiter(limit=login_limit, window_seconds=window_seconds)
        self.api_limiter = InMemoryRateLimiter(limit=api_limit, window_seconds=window_seconds)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if request.method == "OPTIONS" or path.startswith("/health"):
            return await call_next(request)
        ip = _client_ip(request)
        if path in _LOGIN_PATHS and request.method == "POST":
            allowed, retry_after = self.login_limiter.check(f"login:{ip}")
            bucket = "login"
        elif path.startswith("/api/"):
            allowed, retry_after = self.api_limiter.check(f"api:{ip}")
            bucket = "api"
        else:
            return await call_next(request)
        if not allowed:
            response: Response = JSONResponse(
                status_code=429,
                content=build_error_body(
                    "RATE_LIMITED",
                    "Too many requests. Please wait and try again.",
                    request_id=current_request_id(),
                    details={"bucket": bucket, "retry_after_seconds": retry_after},
                ),
                headers={"Retry-After": str(retry_after)},
            )
            return response
        return await call_next(request)
