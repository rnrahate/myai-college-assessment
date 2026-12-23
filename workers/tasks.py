"""Taskiq tasks: durable job execution and periodic system reconciliation.

`execute_job_task` only carries a job id; the authoritative job, lease and workflow state live in
MongoDB, making duplicate deliveries and scheduler re-dispatches safe.

`reconcile_task` runs on the Taskiq scheduler cadence and is itself executed by a worker:
it repairs stale leases, re-dispatches due jobs from MongoDB, opens/closes exams at their
deadlines, repairs evaluation fan-out and archives exams after their grievance window.
"""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.logging import bind_context, get_logger
from workers.broker import broker
from workers.runtime import get_worker_container, worker_identity

logger = get_logger(__name__)

_schedule_settings = get_settings()
RECONCILE_INTERVAL_SECONDS = max(5, int(_schedule_settings.scheduler_interval_seconds))
RECONCILE_SCHEDULE_ID = "myai-system-reconcile"


@broker.task(task_name="myai.execute_job")
async def execute_job_task(job_id: str) -> dict[str, Any]:
    """Execute one durable job by id (idempotent; claiming decides whether work is done)."""
    container = await get_worker_container()
    from ai_engine.jobs.handlers import execute_job

    result = await execute_job(container, job_id, worker_id=worker_identity())
    return dict(result)


@broker.task(
    task_name="myai.reconcile_system",
    schedule=[
        {
            "interval": RECONCILE_INTERVAL_SECONDS,
            "schedule_id": RECONCILE_SCHEDULE_ID,
            "args": [],
            "kwargs": {},
        }
    ],
)
async def reconcile_task() -> dict[str, Any]:
    """Single-system reconciliation tick (scheduler enqueues, one worker executes)."""
    container = await get_worker_container()
    from scheduler.reconciliation import reconcile_system

    bind_context(workflow_id="scheduler:reconcile")
    result = await reconcile_system(container)
    logger.info(
        "reconcile_task_finished",
        requeued=result.get("requeued", 0),
        dispatched=result.get("dispatched", 0),
        opened=result.get("opened_exams", 0),
        closed=result.get("closed_exams", 0),
        archived=result.get("archived_exams", 0),
    )
    return result


__all__ = ["RECONCILE_INTERVAL_SECONDS", "RECONCILE_SCHEDULE_ID", "execute_job_task", "reconcile_task"]
