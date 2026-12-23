"""Per-provider/model circuit breaker (process-local, thread-safe enough for asyncio)."""

from __future__ import annotations

import time


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, reset_seconds: float = 60.0, clock=time.monotonic) -> None:
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def is_open(self, key: str) -> bool:
        opened = self._opened_at.get(key)
        if opened is None:
            return False
        # Once reset_seconds have elapsed the breaker is half-open: allow a trial request.
        return self._clock() - opened < self.reset_seconds

    def record_success(self, key: str) -> None:
        self._failures[key] = 0
        self._opened_at.pop(key, None)

    def record_failure(self, key: str) -> None:
        self._failures[key] = self._failures.get(key, 0) + 1
        if self._failures[key] >= self.failure_threshold:
            self._opened_at[key] = self._clock()

    def state(self, key: str) -> str:
        if self.is_open(key):
            return "open"
        if self._failures.get(key, 0) > 0:
            return "half_open"
        return "closed"

    def reset(self) -> None:
        self._failures.clear()
        self._opened_at.clear()
