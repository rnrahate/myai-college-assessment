"""Durable job reliability: retry/backoff, stale-lease fencing, fault injection.

These are the mechanisms the end-to-end demo exercises (injected fault at
`evaluate_question` -> RETRY -> re-dispatch -> attempt 2 COMPLETED); here they are
verified directly and cheaply, without running a full evaluation.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from ai_engine.deps import FaultInjector
from app.core.exceptions import ProviderTransientError

BASE_ERROR = {
    "type": "ProviderTransientError",
    "code": "INJECTED_INTERRUPTION",
    "message": "Injected transient interruption at node 'evaluate_question'.",
    "retryable": True,
}


async def _new_job(container: Any, clock: Any, *, key: str, max_attempts: int = 3) -> dict[str, Any]:
    now = clock.now()
    job, created = await container.jobs.create_idempotent(
        {
            "idempotency_key": key,
            "type": "evaluate_submission",
            "exam_id": "exam_recovery_test",
            "org_id": "org_recovery_test",
            "payload": {"exam_id": "exam_recovery_test"},
            "created_at": now,
            "max_attempts": max_attempts,
        }
    )
    assert created, "idempotency key must create the job exactly once"
    return job


async def test_idempotency_key_creates_the_job_only_once(container: Any, clock: Any) -> None:
    first = await _new_job(container, clock, key="recovery:idem")
    again, created = await container.jobs.create_idempotent(
        {
            "idempotency_key": "recovery:idem",
            "type": "evaluate_submission",
            "exam_id": "exam_recovery_test",
            "created_at": clock.now(),
        }
    )
    assert created is False
    assert again["id"] == first["id"]


async def test_retryable_failure_backs_off_then_completes_on_attempt_two(
    container: Any, clock: Any
) -> None:
    job = await _new_job(container, clock, key="recovery:retry")
    now = clock.now()

    claim1 = await container.jobs.claim(job["id"], worker_id="worker-1", lease_seconds=30, now=now)
    assert claim1 is not None and claim1["attempts"] == 1

    failed = await container.jobs.fail(
        job["id"],
        claim1["lease_token"],
        error=BASE_ERROR,
        retryable=True,
        now=now,
        base_delay_seconds=5,
    )
    assert failed is not None
    assert failed["status"] == "RETRY"
    assert failed["next_attempt_at"] == now + timedelta(seconds=5)
    assert failed["last_error"]["code"] == "INJECTED_INTERRUPTION"

    # Exponential backoff on the second failure: 5s then 10s.
    due = failed["next_attempt_at"]
    assert await container.jobs.claim(job["id"], worker_id="worker-1", lease_seconds=30, now=now) is None

    claim2 = await container.jobs.claim(job["id"], worker_id="worker-1", lease_seconds=30, now=due)
    assert claim2 is not None and claim2["attempts"] == 2
    failed2 = await container.jobs.fail(
        job["id"],
        claim2["lease_token"],
        error=BASE_ERROR,
        retryable=True,
        now=due,
        base_delay_seconds=5,
    )
    assert failed2 is not None
    assert failed2["next_attempt_at"] == due + timedelta(seconds=10)

    claim3 = await container.jobs.claim(
        job["id"], worker_id="worker-2", lease_seconds=30, now=failed2["next_attempt_at"]
    )
    assert claim3 is not None and claim3["attempts"] == 3
    assert await container.jobs.complete(
        job["id"], claim3["lease_token"], now=failed2["next_attempt_at"], summary={"questions": 3}
    )
    done = await container.jobs.get(job["id"])
    assert done["status"] == "COMPLETED"
    assert done["result_summary"] == {"questions": 3}


async def test_exhausted_attempts_dead_letter(container: Any, clock: Any) -> None:
    job = await _new_job(container, clock, key="recovery:dead", max_attempts=2)
    now = clock.now()
    for attempt in range(2):
        claim = await container.jobs.claim(job["id"], worker_id="w", lease_seconds=30, now=now)
        assert claim is not None and claim["attempts"] == attempt + 1
        failed = await container.jobs.fail(
            job["id"],
            claim["lease_token"],
            error=BASE_ERROR,
            retryable=True,
            now=now,
            base_delay_seconds=1,
        )
        assert failed is not None
        now = failed["next_attempt_at"]
    assert failed["status"] == "DEAD_LETTER"
    # A dead-lettered job is never claimable again.
    assert await container.jobs.claim(job["id"], worker_id="w", lease_seconds=30, now=now + timedelta(days=1)) is None


async def test_non_retryable_failure_goes_straight_to_failed(container: Any, clock: Any) -> None:
    job = await _new_job(container, clock, key="recovery:hard")
    now = clock.now()
    claim = await container.jobs.claim(job["id"], worker_id="w", lease_seconds=30, now=now)
    assert claim is not None
    failed = await container.jobs.fail(
        job["id"],
        claim["lease_token"],
        error={"type": "ValidationAppError", "code": "INVALID_STATE", "message": "bad payload", "retryable": False},
        retryable=False,
        now=now,
        base_delay_seconds=1,
    )
    assert failed is not None and failed["status"] == "FAILED"


async def test_stale_worker_lease_is_fenced_and_requeued(container: Any, clock: Any) -> None:
    """A crashed worker's RUNNING job must return to the queue without double-completing."""
    job = await _new_job(container, clock, key="recovery:stale")
    now = clock.now()
    claim = await container.jobs.claim(job["id"], worker_id="crashed", lease_seconds=10, now=now)
    assert claim is not None

    # The lease expires; reconciliation re-queues it (stale-worker fencing).
    later = now + timedelta(seconds=11)
    requeued = await container.jobs.requeue_stale(later)
    assert [j["id"] for j in requeued] == [job["id"]]
    stale = await container.jobs.get(job["id"])
    assert stale["status"] == "RETRY"
    assert stale["lease_token"] is None
    assert stale["last_error"]["type"] == "StaleLease"

    # The dead worker cannot finish its old lease; a fresh worker can.
    assert await container.jobs.complete(job["id"], claim["lease_token"], now=later) is False
    fresh = await container.jobs.claim(job["id"], worker_id="worker-2", lease_seconds=30, now=later)
    assert fresh is not None and fresh["worker_id"] == "worker-2"
    assert fresh["attempts"] == 2  # the stale attempt was preserved


async def test_graceful_release_does_not_consume_an_attempt(container: Any, clock: Any) -> None:
    job = await _new_job(container, clock, key="recovery:release")
    now = clock.now()
    claim = await container.jobs.claim(job["id"], worker_id="w", lease_seconds=30, now=now)
    assert claim is not None
    assert await container.jobs.release(job["id"], claim["lease_token"], now=now) is True
    released = await container.jobs.get(job["id"])
    assert released["status"] == "RETRY"
    assert released["attempts"] == 0
    again = await container.jobs.claim(job["id"], worker_id="w", lease_seconds=30, now=now)
    assert again is not None and again["attempts"] == 1


# --------------------------------------------------------------------------- fault injection


def test_fault_injector_fires_once_per_configured_node() -> None:
    faults = FaultInjector(fail_nodes={"evaluate_question": 1})
    with pytest.raises(ProviderTransientError) as exc_info:
        faults.maybe_fail("evaluate_question")
    assert exc_info.value.code == "INJECTED_INTERRUPTION"
    # Second call passes: exactly one injected interruption, then recovery.
    faults.maybe_fail("evaluate_question")
    # Unrelated nodes are untouched.
    faults.maybe_fail("supervise")


def test_fault_injector_is_inert_by_default() -> None:
    FaultInjector().maybe_fail("evaluate_question")
    FaultInjector(fail_nodes={}).maybe_fail("evaluate_question")


async def test_reconcile_system_is_safe_on_a_quiet_database(container: Any, clock: Any) -> None:
    from scheduler.reconciliation import reconcile_system

    result = await reconcile_system(container, clock.now())
    for key in ("stale_requeued", "due_jobs", "dispatched", "opened_exams", "closed_exams", "review_pending_promoted"):
        assert key in result, f"reconcile_system must report '{key}'"
    assert "jobs_error" not in result
