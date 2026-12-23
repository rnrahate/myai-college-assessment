"""Authorised job status, retry, exam job listing and authenticated SSE progress.

SSE is implemented directly with `StreamingResponse`: durable progress events are persisted in
MongoDB in per-job sequence order; the stream polls after the last delivered sequence
(`Last-Event-ID` header or `after_seq` query), sends heartbeats and replays missed events on
reconnect. A client disconnect only closes this HTTP response; the durable Taskiq job keeps
running. Redis pub/sub is only a latency optimisation and never required for delivery.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Request
from starlette.responses import StreamingResponse

from ai_engine.streaming.event_sanitizer import sanitize_event
from app.auth.rbac import Permission
from app.core.exceptions import NotFoundError, PermissionDeniedError
from app.core.logging import get_logger
from app.dependencies import get_container, require_permission
from app.schemas.grading import JobOut, JobStatusResponse
from app.services import job_service
from app.services.access import ensure_student_enrolled, ensure_teacher_owns_exam, user_id

logger = get_logger(__name__)

router = APIRouter(tags=["jobs"])

JOB_VIEW = require_permission(Permission.JOB_VIEW)
JOB_RETRY = require_permission(Permission.JOB_RETRY)

_TERMINAL = {"COMPLETED", "FAILED", "DEAD_LETTER", "CANCELLED"}
_PAUSED = {"awaiting_approval", "awaiting_review"}


async def authorize_job(c: Any, job: dict[str, Any] | None, user: dict[str, Any]) -> dict[str, Any]:
    """Resource-level job authorization. Raises NotFound to avoid leaking other tenants' job ids."""
    if not job or job.get("org_id") != user.get("org_id"):
        raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
    role = user.get("role")
    if role in {"teacher", "ai_service"}:
        if job.get("exam_id"):
            exam = await c.exams.get(job["exam_id"])
            if not exam:
                raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
            await ensure_teacher_owns_exam(c, exam, user)
        elif role != "teacher" or job.get("created_by") != user_id(user):
            raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
        return job
    if role == "student":
        # Students may only follow the evaluation job of their own submission.
        payload = job.get("payload") or {}
        if job.get("type") != "evaluate_submission" or payload.get("student_id") != user_id(user):
            raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
        exam = await c.exams.get(job.get("exam_id") or "")
        if not exam:
            raise NotFoundError("Job not found.", code="JOB_NOT_FOUND")
        await ensure_student_enrolled(c, exam, user)
        return job
    raise PermissionDeniedError("Your role cannot access jobs.", code="PERMISSION_DENIED")


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    """Drop internal payload/lease details; expose safe status metadata."""
    out = JobOut.model_validate(job).model_dump(mode="json")
    out["type"] = job.get("type")
    out["workflow_id"] = job.get("workflow_id")
    return out


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Job status with sanitized progress events",
    description="Authorised teacher (exam owner) or the student who owns the evaluated submission. Supports incremental polling with `after_seq`.",
)
async def get_job_status(
    job_id: str,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    user: dict[str, Any] = Depends(JOB_VIEW),
    c: Any = Depends(get_container),
) -> JobStatusResponse:
    job = await authorize_job(c, await c.jobs.get(job_id), user)
    payload = await job_service.job_status_payload(c, job, after_seq=after_seq, limit=limit)
    return JobStatusResponse(
        job=JobOut.model_validate(payload["job"]),
        latest_seq=payload["latest_seq"],
        events=[sanitize_event(e) for e in payload["events"]],
    )


@router.post(
    "/jobs/{job_id}/retry",
    response_model=JobOut,
    summary="Retry a failed, dead-lettered or retry-scheduled job (teacher)",
    description="Resets bounded attempts and re-dispatches the durable job. Idempotent workflow checkpoints prevent duplicate academic outcomes.",
)
async def retry_job(
    job_id: str,
    user: dict[str, Any] = Depends(JOB_RETRY),
    c: Any = Depends(get_container),
) -> JobOut:
    job = await job_service.retry_job(c, job_id, user)
    return JobOut.model_validate(job)


@router.get(
    "/exams/{exam_id}/jobs",
    response_model=list[JobOut],
    summary="List durable jobs for an exam (teacher)",
)
async def list_exam_jobs(
    exam_id: str,
    job_type: str | None = Query(default=None),
    user: dict[str, Any] = Depends(JOB_VIEW),
    c: Any = Depends(get_container),
) -> list[JobOut]:
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("org_id") != user.get("org_id"):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    jobs = await c.jobs.list_by_exam(exam_id, job_type=job_type)
    return [JobOut.model_validate(j) for j in jobs]


def _parse_last_event_id(last_event_id: str | None) -> int | None:
    if not last_event_id:
        return None
    try:
        return max(0, int(str(last_event_id).strip()))
    except (TypeError, ValueError):
        return None


def _sse(event: str, data: dict[str, Any], *, event_id: str | None = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'), default=str)}")
    return "\n".join(lines) + "\n\n"


async def _event_stream(c: Any, job_id: str, after_seq: int, request: Request) -> AsyncIterator[str]:
    settings = c.settings
    poll_interval = max(0.05, float(settings.sse_poll_interval_seconds))
    heartbeat = max(1.0, float(settings.sse_heartbeat_seconds))
    last_seq = after_seq
    last_beat = time.monotonic()
    try:
        while True:
            if await request.is_disconnected():
                break
            events = await c.progress.list_for_job(job_id, after_seq=last_seq, limit=200)
            for raw in events:
                last_seq = int(raw["seq"])
                yield _sse("progress", sanitize_event(raw), event_id=str(last_seq))
            if events:
                last_beat = time.monotonic()
                continue
            job = await c.jobs.get(job_id)
            if job is None:
                yield _sse("error", {"code": "JOB_NOT_FOUND", "message": "Job no longer exists."})
                break
            if job.get("status") in _TERMINAL:
                # The terminal event is persisted just after status commit; give it a brief moment.
                await asyncio.sleep(0.05)
                tail = await c.progress.list_for_job(job_id, after_seq=last_seq, limit=200)
                for raw in tail:
                    last_seq = int(raw["seq"])
                    yield _sse("progress", sanitize_event(raw), event_id=str(last_seq))
                summary = job.get("result_summary") or {}
                paused = summary.get("status") in _PAUSED
                yield _sse(
                    "done",
                    {
                        "job_id": job_id,
                        "status": job.get("status"),
                        "paused": paused,
                        "workflow_status": summary.get("status"),
                        "latest_seq": last_seq,
                    },
                )
                break
            if time.monotonic() - last_beat >= heartbeat:
                last_beat = time.monotonic()
                yield ": heartbeat\n\n"
            await asyncio.sleep(poll_interval)
    except asyncio.CancelledError:  # client disconnected: never touch the durable job
        raise
    except Exception as exc:  # stream errors are reported as a final safe event
        logger.warning("sse_stream_failed", job_id=job_id, exc_type=type(exc).__name__)
        yield _sse("error", {"code": "STREAM_ERROR", "message": "Progress stream interrupted; reconnect to resume."})


@router.get(
    "/jobs/{job_id}/events",
    summary="Authenticated server-sent events for job progress",
    description=(
        "text/event-stream of sanitized progress events. Reconnect with the standard `Last-Event-ID` "
        "header (or `after_seq` query) to replay missed events. Heartbeat comments are sent while idle; "
        "the final `done` event reports the durable job status. Disconnecting does not stop the job."
    ),
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Sanitized progress event stream",
        }
    },
)
async def stream_job_events(
    job_id: str,
    request: Request,
    after_seq: int = Query(default=0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    user: dict[str, Any] = Depends(JOB_VIEW),
    c: Any = Depends(get_container),
) -> StreamingResponse:
    await authorize_job(c, await c.jobs.get(job_id), user)
    resume_from = _parse_last_event_id(last_event_id)
    start_seq = resume_from if resume_from is not None else after_seq
    headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        _event_stream(c, job_id, start_seq, request),
        media_type="text/event-stream",
        headers=headers,
    )


__all__ = ["authorize_job", "router"]
