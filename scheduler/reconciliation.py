"""System reconciliation tick: stale leases, due job dispatch, deadlines, orphan upload cleanup.

Invoked by the Taskiq scheduler via the `reconcile_system` task. This module is import-safe and
testable with any container (including FixedClock + inline dispatcher).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ai_engine.streaming import events as ev
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.repositories.jobs import JOB_DEAD_LETTER, JOB_RETRY, JOB_RUNNING
from app.services.job_service import dispatch_job, emit_job_event
from scheduler.deadline_checker import process_deadlines

logger = get_logger(__name__)

_ORPHAN_GRACE_SECONDS = 24 * 3600
_CLOSED_FOR_CLEANUP = {
    lc.CLOSED,
    lc.EVALUATING,
    lc.REVIEW_PENDING,
    lc.RESULTS_DECLARED,
    lc.GRIEVANCE_PERIOD,
    lc.ARCHIVED,
}


async def _dead_letter_exhausted_stale_job(c: Any, job: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    """A stale-lease job that has already consumed its full attempt budget is dead-lettered."""
    error = {
        "type": "StaleLease",
        "code": "STALE_LEASE_EXHAUSTED",
        "message": "Worker lease expired after the maximum attempt budget was consumed.",
        "retryable": False,
    }
    res = await c.jobs.col.find_one_and_update(
        {"_id": job["id"], "status": JOB_RETRY, "attempts": {"$gte": int(job.get("max_attempts") or 3)}},
        {
            "$set": {
                "status": JOB_DEAD_LETTER,
                "last_error": error,
                "lease_token": None,
                "lease_expires_at": None,
                "completed_at": now,
                "updated_at": now,
            }
        },
        return_document=True,
    )
    if res is None:
        return None
    raw = res.get("value") if isinstance(res, dict) and "value" in res else res
    from app.repositories.base import from_mongo

    updated = from_mongo(raw)
    if updated is None:
        return None
    await emit_job_event(
        c,
        updated,
        stage=ev.STAGE_JOB,
        status=ev.STATUS_DEAD_LETTER,
        message="Worker lease expired and retries are exhausted; manual review required.",
        now=now,
        retryable=False,
        terminal=True,
        attempt=updated.get("attempts"),
        max_attempts=updated.get("max_attempts"),
        error_code="STALE_LEASE_EXHAUSTED",
        job_type=updated.get("type"),
    )
    try:
        from ai_engine.jobs.handlers import _sync_run_status_after_failure

        await _sync_run_status_after_failure(c, updated, JOB_DEAD_LETTER, now, error)
    except Exception as exc:
        logger.warning("stale_job_run_sync_failed", job_id=job["id"], exc_type=type(exc).__name__)
    return updated


async def reconcile_jobs(c: Any, now: datetime) -> dict[str, Any]:
    """Repair stale leases and re-dispatch all due jobs from MongoDB (Redis loss recovery)."""
    requeued = await c.jobs.requeue_stale(now)
    retryable_stale: list[dict[str, Any]] = []
    dead_lettered = 0
    for job in requeued:
        if int(job.get("attempts") or 0) >= int(job.get("max_attempts") or 3):
            updated = await _dead_letter_exhausted_stale_job(c, job, now)
            if updated is not None:
                dead_lettered += 1
        else:
            retryable_stale.append(job)
    due = await c.jobs.list_due(now, limit=200)
    candidates: dict[str, dict[str, Any]] = {}
    for job in [*retryable_stale, *due]:
        if job.get("status") in {"PENDING", JOB_RETRY}:
            candidates[job["id"]] = job
    dispatched = 0
    dispatch_failures = 0
    for job in candidates.values():
        result = await dispatch_job(c, job)
        if result.get("dispatched"):
            dispatched += 1
        else:
            dispatch_failures += 1
    return {
        "stale_requeued": len(requeued),
        "stale_dead_lettered": dead_lettered,
        "due_jobs": len(candidates),
        "dispatched": dispatched,
        "dispatch_failures": dispatch_failures,
    }


async def cleanup_orphaned_uploads(c: Any, now: datetime) -> dict[str, int]:
    """Remove uncommitted / superseded submission binaries after the deadline.

    Replacement history rows remain (with sha256 and file ids) for audit, but the binary of a
    non-current version is deleted once the exam is closed and the file is older than a grace
    period (24h). Never touches current files or documents of open exams.
    """
    cutoff = now - timedelta(seconds=_ORPHAN_GRACE_SECONDS)
    orphans = await c.documents.list_orphans(cutoff)
    deleted_docs = 0
    deleted_binaries = 0
    exam_cache: dict[str, dict[str, Any] | None] = {}
    for doc in orphans:
        exam_id = doc.get("exam_id")
        if not exam_id:
            continue
        if exam_id not in exam_cache:
            exam_cache[exam_id] = await c.exams.get(exam_id)
        exam = exam_cache[exam_id]
        if not exam or exam.get("status") not in _CLOSED_FOR_CLEANUP:
            continue
        # Confirm it is not the current document of a submission (defensive; is_current is False).
        still_current = await c.submissions.col.find_one({"current_document_id": doc["id"]}, {"_id": 1})
        if still_current is not None:
            continue
        file_id = doc.get("file_id")
        if file_id and await c.gridfs.delete(file_id):
            deleted_binaries += 1
        await c.documents.set_status(doc["id"], "DELETED", now)
        await c.documents.col.update_one({"_id": doc["id"]}, {"$set": {"is_current": False, "deleted_at": now}})
        deleted_docs += 1
    return {"orphan_documents_deleted": deleted_docs, "orphan_binaries_deleted": deleted_binaries}


async def reconcile_system(c: Any, now: datetime | None = None) -> dict[str, Any]:
    """Full reconciliation tick. Individual stage errors are isolated and reported."""
    now = now or c.clock.now()
    result: dict[str, Any] = {"timestamp": now.isoformat()}
    try:
        jobs_result = await reconcile_jobs(c, now)
        result.update(jobs_result)
    except Exception as exc:
        logger.error("reconcile_jobs_failed", exc_type=type(exc).__name__)
        result["jobs_error"] = type(exc).__name__
    deadlines = await process_deadlines(c, now)
    open_close = deadlines.get("open_close") if isinstance(deadlines.get("open_close"), dict) else {}
    fanout = deadlines.get("fanout") if isinstance(deadlines.get("fanout"), dict) else {}
    archive = deadlines.get("archive") if isinstance(deadlines.get("archive"), list) else []
    review_pending = deadlines.get("review_pending") if isinstance(deadlines.get("review_pending"), list) else []
    result.update(
        {
            "opened_exams": len(open_close.get("opened") or []),
            "closed_exams": len(open_close.get("closed") or []),
            "fanout_repaired": len(fanout.get("repaired") or []),
            "fanout_failed": len(fanout.get("failed") or []),
            "review_pending_promoted": len(review_pending),
            "archived_exams": len(archive),
        }
    )
    try:
        orphan_result = await cleanup_orphaned_uploads(c, now)
        result.update(orphan_result)
    except Exception as exc:
        logger.warning("orphan_cleanup_failed", exc_type=type(exc).__name__)
        result["orphan_cleanup_error"] = type(exc).__name__
    # Watchdog: jobs stuck RUNNING past their lease are left to the next tick's requeue_stale.
    stuck_running = await c.jobs.col.count_documents({"status": JOB_RUNNING})
    result["jobs_running"] = int(stuck_running)
    return result


__all__ = ["cleanup_orphaned_uploads", "reconcile_jobs", "reconcile_system"]
