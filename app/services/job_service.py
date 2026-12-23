"""Durable job helpers: idempotent enqueue, dispatch, progress events, authorised retry."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ai_engine.streaming import events as ev
from ai_engine.streaming.events import build_event
from app.core.exceptions import ConflictError, NotFoundError
from app.core.ids import new_id
from app.core.logging import get_logger
from app.repositories.jobs import JOB_DEAD_LETTER, JOB_FAILED, JOB_PENDING, JOB_RETRY
from app.services.access import ensure_teacher_owns_exam, user_org
from infrastructure.observability.tracing import get_observability

logger = get_logger(__name__)

TERMINAL_JOB_STATUSES = {ev.STATUS_COMPLETED, JOB_FAILED, JOB_DEAD_LETTER}
RETRYABLE_JOB_STATUSES = {JOB_FAILED, JOB_DEAD_LETTER, JOB_RETRY}


async def emit_job_event(
    c: Any,
    job: dict[str, Any] | None,
    *,
    stage: str,
    status: str,
    message: str,
    now: datetime,
    completed: int | None = None,
    total: int | None = None,
    retryable: bool | None = None,
    terminal: bool = False,
    **meta: Any,
) -> dict[str, Any] | None:
    """Persist a sanitised progress event for a job. Never raises (progress is best effort)."""
    if c.events is None or not job:
        return None
    if not job.get("id"):
        return None
    payload_job = {
        "id": job["id"],
        "workflow_id": job.get("workflow_id") or job["id"],
        "exam_id": job.get("exam_id"),
        "org_id": job.get("org_id"),
    }
    event = build_event(
        job=payload_job,
        stage=stage,
        status=status,
        message=message,
        timestamp=now,
        completed=completed,
        total=total,
        retryable=retryable,
        terminal=terminal,
        meta=meta,
    )
    # Mirror the stage transition to Langfuse/LangSmith (identifiers + enums only).
    obs = get_observability(c)
    if obs is not None:
        obs.trace_event(
            "job.stage",
            metadata={
                "job_id": payload_job["id"],
                "workflow_id": payload_job["workflow_id"],
                "exam_id": payload_job["exam_id"],
                "org_id": payload_job["org_id"],
                "stage": stage,
                "status": status,
                "completed": completed,
                "total": total,
                "terminal": terminal,
                "job_type": job.get("type") or meta.get("job_type"),
            },
        )
    try:
        return await c.events.emit(event, job=payload_job)
    except Exception as exc:
        logger.warning("job_event_emit_failed", job_id=job.get("id"), exc_type=type(exc).__name__)
        return None


async def enqueue_job(
    c: Any,
    *,
    org_id: str,
    exam_id: str | None,
    job_type: str,
    ref_id: str | None,
    idempotency_key: str,
    created_by: str | None,
    payload: dict[str, Any],
    now: datetime,
    workflow_id: str | None = None,
    max_attempts: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Create a job once per idempotency key. Emits `queued` only when newly created."""
    workflow = workflow_id or new_id("wf")
    job, created = await c.jobs.create_idempotent(
        {
            "org_id": org_id,
            "exam_id": exam_id,
            "type": job_type,
            "ref_id": ref_id,
            "idempotency_key": idempotency_key,
            "workflow_id": workflow,
            "created_by": created_by,
            "payload": payload or {},
            "created_at": now,
            "max_attempts": int(max_attempts or c.settings.job_max_attempts),
        }
    )
    if created:
        await emit_job_event(
            c,
            job,
            stage=ev.STAGE_JOB,
            status=ev.STATUS_QUEUED,
            message=f"Job '{job_type}' queued.",
            now=now,
            attempt=0,
            max_attempts=job.get("max_attempts"),
        )
    return job, created


async def dispatch_job(c: Any, job: dict[str, Any]) -> dict[str, Any]:
    """Hand a durable job to the configured dispatcher. Redis loss is recovered by reconciliation."""
    dispatcher = getattr(c, "dispatcher", None)
    if dispatcher is None or not job:
        return {"dispatched": False}
    try:
        return dict(await dispatcher.dispatch(job["id"]))
    except Exception as exc:  # dispatch is best-effort; job stays PENDING for scheduler reconciliation
        logger.error("job_dispatch_failed", job_id=job.get("id"), exc_type=type(exc).__name__)
        return {"dispatched": False, "error": type(exc).__name__}


async def retry_job(c: Any, job_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Authorised manual retry of a failed / dead-lettered / retry-scheduled job."""
    job = await c.jobs.get(job_id)
    if not job or job.get("org_id") != user_org(user):
        raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
    if job.get("exam_id"):
        exam = await c.exams.get(job["exam_id"])
        if not exam:
            raise NotFoundError("Exam for this job was not found.", code="EXAM_NOT_FOUND")
        await ensure_teacher_owns_exam(c, exam, user)
    elif user.get("role") != "teacher":
        raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
    if job.get("status") not in RETRYABLE_JOB_STATUSES:
        raise ConflictError(
            "Only failed, dead-lettered or retry-scheduled jobs can be retried.",
            code="JOB_NOT_RETRYABLE",
            details={"status": job.get("status")},
        )
    now = c.clock.now()
    updated = await c.jobs.set_status(
        job_id,
        JOB_RETRY,
        now,
        attempts=0,
        next_attempt_at=now,
        last_error=None,
        lease_token=None,
        lease_expires_at=None,
        worker_id=None,
    )
    await emit_job_event(
        c,
        updated,
        stage=ev.STAGE_JOB,
        status=ev.STATUS_RETRY,
        message="Job retry requested by teacher.",
        now=now,
        retryable=True,
        attempt=0,
        max_attempts=(updated or job).get("max_attempts"),
    )
    await c.audit.log(
        action="job.retry_requested",
        org_id=job.get("org_id"),
        actor_id=user.get("id"),
        actor_role=user.get("role"),
        resource_type="job",
        resource_id=job_id,
        exam_id=job.get("exam_id"),
        timestamp=now,
        metadata={"type": job.get("type"), "previous_status": job.get("status")},
    )
    if updated is not None:
        await dispatch_job(c, updated)
    return await c.jobs.get(job_id) or updated or job


async def job_status_payload(c: Any, job: dict[str, Any], *, after_seq: int = 0, limit: int = 500) -> dict[str, Any]:
    events = await c.progress.list_for_job(job["id"], after_seq=after_seq, limit=limit)
    latest = await c.progress.latest_seq(job["id"])
    return {"job": job, "latest_seq": latest, "events": events}


__all__ = [
    "JOB_PENDING",
    "RETRYABLE_JOB_STATUSES",
    "dispatch_job",
    "emit_job_event",
    "enqueue_job",
    "job_status_payload",
    "retry_job",
]
