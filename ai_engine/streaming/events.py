"""Progress event contract constants and builders (sanitized, safe for UI)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.core.ids import new_id

# Stages
STAGE_JOB = "job"
STAGE_VALIDATION = "file_validation"
STAGE_NATIVE = "native_extraction"
STAGE_OCR = "ocr"
STAGE_OCR_FALLBACK = "ocr_fallback"
STAGE_EXTRACTION = "extraction_completed"
STAGE_MAPPING = "mapping"
STAGE_QUESTIONS = "question_formatting"
STAGE_EMBEDDINGS = "embeddings"
STAGE_RUBRIC = "rubric"
STAGE_RUBRIC_APPROVAL = "rubric_approval"
STAGE_EVALUATION = "evaluation"
STAGE_QUESTION_SCORED = "question_scored"
STAGE_FEEDBACK = "feedback"
STAGE_VERIFICATION = "verification"
STAGE_REVIEW = "review"
STAGE_GRIEVANCE = "grievance"
STAGE_ARCHIVE = "archive"

# Status values
STATUS_QUEUED = "queued"
STATUS_STARTED = "started"
STATUS_PROGRESS = "progress"
STATUS_COMPLETED = "completed"
STATUS_AWAITING_APPROVAL = "awaiting_approval"
STATUS_AWAITING_REVIEW = "awaiting_review"
STATUS_RETRY = "retry"
STATUS_FAILED = "failed"
STATUS_DEAD_LETTER = "dead_letter"
STATUS_FALLBACK = "fallback"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_COMPLETED_WITH_WARNINGS = "completed_with_warnings"

TERMINAL_STATUSES = {STATUS_COMPLETED, STATUS_FAILED, STATUS_DEAD_LETTER, STATUS_COMPLETED_WITH_WARNINGS}


def utc_iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(UTC)).astimezone(UTC).isoformat()


def build_event(
    *,
    job: dict[str, Any],
    stage: str,
    status: str,
    message: str,
    timestamp: datetime | None = None,
    completed: int | None = None,
    total: int | None = None,
    retryable: bool | None = None,
    terminal: bool = False,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "event_id": new_id("evt"),
        "job_id": job["id"],
        "workflow_id": job.get("workflow_id") or job["id"],
        "exam_id": job.get("exam_id"),
        "org_id": job.get("org_id"),
        "stage": stage,
        "status": status,
        "message": message,
        "timestamp": utc_iso(timestamp),
        "completed": completed,
        "total": total,
        "retryable": retryable,
        "terminal": terminal,
        "meta": meta or {},
    }
