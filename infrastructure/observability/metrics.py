"""Lightweight in-process metrics (counters/histograms) exposed at /health/metrics.

No external dependency: Prometheus/OpenTelemetry exporters can be layered on top later.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Counter[str] = Counter()
        self._timings: dict[str, list[float]] = {}

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._timings.setdefault(name, []).append(float(value))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            timings = {
                k: {
                    "count": len(v),
                    "avg_ms": round(sum(v) / len(v), 2) if v else 0.0,
                    "max_ms": round(max(v), 2) if v else 0.0,
                }
                for k, v in self._timings.items()
            }
            return {"counters": dict(self._counters), "timings": timings}

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._timings.clear()


METRICS = Metrics()
