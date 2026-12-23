"""Offline throughput smoke (marked `slow`; deselect with `-m "not slow"`).

Not a benchmark claim: it only proves the API and the job store stay responsive
under modest concurrency on a developer machine, with no live provider calls.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport

from app.main import create_app

REQUESTS = 100
# Generous budgets: these are guardrails against accidental O(n) regressions,
# not performance targets.
MAX_P95_SECONDS = 2.0
MIN_REQUESTS_PER_SECOND = 20.0


@pytest_asyncio.fixture
async def api(container: Any, settings: Any) -> Any:
    app = create_app(settings, container=container)
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver", timeout=30.0
    ) as client:
        yield client


def _percentile(sorted_values: list[float], pct: float) -> float:
    idx = min(len(sorted_values) - 1, round(pct * (len(sorted_values) - 1)))
    return sorted_values[idx]


@pytest.mark.slow
async def test_authenticated_read_throughput(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    login = await api.post(
        "/api/v1/auth/login",
        json={"email": "teacher@demo.invalid", "password": seeded["password"]},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    # Warm-up (keeps the first request's index/connection setup out of the numbers).
    assert (await api.get("/api/v1/users/me", headers=headers)).status_code == 200

    async def timed_get() -> tuple[float, httpx.Response]:
        t0 = time.perf_counter()
        resp = await api.get("/api/v1/users/me", headers=headers)
        return time.perf_counter() - t0, resp

    start = time.perf_counter()
    results = await asyncio.gather(*(timed_get() for _ in range(REQUESTS)))
    elapsed = time.perf_counter() - start

    latencies = sorted(latency for latency, resp in results if resp.status_code == 200)
    assert len(latencies) == REQUESTS, "some concurrent reads failed"
    throughput = REQUESTS / elapsed
    assert throughput >= MIN_REQUESTS_PER_SECOND, f"only {throughput:.1f} req/s"
    assert _percentile(latencies, 0.95) <= MAX_P95_SECONDS


@pytest.mark.slow
async def test_job_store_write_throughput(container: Any, clock: Any) -> None:
    now = clock.now()
    jobs = [
        container.jobs.create_idempotent(
            {
                "idempotency_key": f"load:{i}",
                "type": "evaluate_submission",
                "exam_id": f"exam_load_{i}",
                "payload": {},
                "created_at": now,
            }
        )
        for i in range(50)
    ]
    start = time.perf_counter()
    results = await asyncio.gather(*jobs)
    elapsed = time.perf_counter() - start

    assert all(created for _, created in results)
    assert elapsed < 10.0, f"50 idempotent job inserts took {elapsed:.1f}s"

    due = await container.jobs.list_due(now, limit=200)
    assert len(due) >= 50
