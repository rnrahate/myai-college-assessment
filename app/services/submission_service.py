"""Student submissions: validated upload/replace until the UTC deadline, status, preview.

Commit policy:
- The server clock decides eligibility: the exam must be OPEN and `now < deadline_at`.
- A new upload is fully validated and stored in GridFS *before* the submission's current
  pointer is switched. A failed validation never touches the existing valid file.
- `SubmissionRepository.replace_current_file` only matches ACTIVE submissions, and
  `freeze` captures the version atomically at close, so a late upload either loses to
  the freeze (rejected, new binary cleaned up) or commits just before it (and its
  version is the one frozen). The previous valid version stays as history.
"""

from __future__ import annotations

from typing import Any

from pymongo.errors import DuplicateKeyError

from app.core.exceptions import (
    AppError,
    DeadlinePassedError,
    NotFoundError,
    PermissionDeniedError,
)
from app.core.ids import new_id
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.schemas.submission import SubmissionStatusOut
from app.services.access import (
    ensure_student_enrolled,
    ensure_teacher_owns_exam,
    get_exam_for_user,
    user_id,
)
from app.services.document_service import (
    _audit_rejection,
    build_preview_payload,
    inspect_and_store_file,
)

logger = get_logger(__name__)


def _ensure_open_for_submission(exam: dict[str, Any], now: Any) -> None:
    if exam["status"] != lc.OPEN:
        if exam["status"] in {lc.READY}:
            raise DeadlinePassedError(
                "This exam is not open for submissions yet.",
                code="EXAM_NOT_OPEN",
                details={"status": exam["status"], "opens_at": exam["opens_at"].isoformat()},
            )
        raise DeadlinePassedError(
            "The submission window for this exam is closed.",
            code="EXAM_NOT_OPEN",
            details={"status": exam["status"]},
        )
    if now >= exam["deadline_at"]:
        raise DeadlinePassedError(
            "The submission deadline has passed; no further uploads or replacements are accepted.",
            code="DEADLINE_PASSED",
            details={"deadline_at": exam["deadline_at"].isoformat()},
        )


async def _discard_uncommitted(c: Any, doc: dict[str, Any]) -> None:
    """Remove a validated file that could not be committed (e.g. lost a deadline race)."""
    try:
        await c.gridfs.delete(doc["file_id"])
        await c.documents.delete(doc["id"])
    except Exception as exc:  # cleanup failure must not mask the deadline error
        logger.warning("uncommitted_upload_cleanup_failed", document_id=doc.get("id"), exc_type=type(exc).__name__)


async def _commit_new(c: Any, exam: dict[str, Any], student: dict[str, Any], doc: dict[str, Any], now: Any) -> dict[str, Any]:
    history_entry = {
        "version": doc["version"],
        "document_id": doc["id"],
        "file_id": doc["file_id"],
        "filename": doc["filename"],
        "sha256": doc["sha256"],
        "size": doc["size"],
        "action": "create",
        "at": now,
    }
    submission = {
        "id": new_id("subm"),
        "org_id": exam["org_id"],
        "exam_id": exam["id"],
        "student_id": user_id(student),
        "current_document_id": doc["id"],
        "current_file_id": doc["file_id"],
        "version": doc["version"],
        "status": "ACTIVE",
        "uploaded_at": now,
        "updated_at": now,
        "frozen_at": None,
        "frozen_version": None,
        "history": [history_entry],
    }
    return await c.submissions.create(submission)


async def _commit_replace(c: Any, existing: dict[str, Any], doc: dict[str, Any], now: Any) -> dict[str, Any] | None:
    history_entry = {
        "version": doc["version"],
        "document_id": doc["id"],
        "file_id": doc["file_id"],
        "filename": doc["filename"],
        "sha256": doc["sha256"],
        "size": doc["size"],
        "action": "replace",
        "at": now,
    }
    updated = await c.submissions.replace_current_file(
        existing["id"],
        document_id=doc["id"],
        file_id=doc["file_id"],
        version=doc["version"],
        now=now,
        history_entry=history_entry,
    )
    if updated is not None and existing.get("current_document_id"):
        await c.documents.set_current(existing["current_document_id"], False, now)
    return updated


async def upload_submission(
    c: Any,
    exam_id: str,
    student: dict[str, Any],
    *,
    filename: str,
    content_type: str | None,
    data: bytes,
    expected_submission_id: str | None = None,
) -> dict[str, Any]:
    exam = await get_exam_for_user(c, exam_id, student)
    await ensure_student_enrolled(c, exam, student)
    now = c.clock.now()
    _ensure_open_for_submission(exam, now)
    existing = await c.submissions.get_by_exam_student(exam_id, user_id(student))
    if expected_submission_id and (not existing or existing["id"] != expected_submission_id):
        raise NotFoundError("Submission not found for this student and exam.", code="SUBMISSION_NOT_FOUND")
    if existing and existing.get("status") != "ACTIVE":
        raise DeadlinePassedError(
            "This submission is frozen and can no longer be replaced.",
            code="SUBMISSION_FROZEN",
            details={"status": existing.get("status")},
        )
    next_version = int((existing or {}).get("version") or 0) + 1
    try:
        doc = await inspect_and_store_file(
            c,
            org_id=exam["org_id"],
            exam_id=exam_id,
            kind="submission",
            owner_id=user_id(student),
            filename=filename,
            content_type=content_type,
            data=data,
            version=next_version,
            is_current=True,
        )
    except AppError as exc:
        await _audit_rejection(c, action="submission.upload_rejected", user=student, exam_id=exam_id, exc=exc, filename=filename)
        raise

    if existing is None:
        try:
            submission = await _commit_new(c, exam, student, doc, now)
            action = "submission.uploaded"
        except DuplicateKeyError:
            # Concurrent first upload by the same student: treat as a replacement of the winner.
            existing = await c.submissions.get_by_exam_student(exam_id, user_id(student))
            if existing is None:
                await _discard_uncommitted(c, doc)
                raise DeadlinePassedError(
                    "The submission window closed while your upload was being committed.",
                    code="DEADLINE_PASSED",
                ) from None
            if existing.get("status") != "ACTIVE":
                await _discard_uncommitted(c, doc)
                raise DeadlinePassedError(
                    "The submission was frozen before this upload could be committed.",
                    code="DEADLINE_PASSED",
                ) from None
            submission = await _commit_replace(c, existing, doc, now)
            action = "submission.replaced"
    else:
        submission = await _commit_replace(c, existing, doc, now)
        action = "submission.replaced"

    if submission is None:
        await _discard_uncommitted(c, doc)
        raise DeadlinePassedError(
            "The submission deadline passed before this upload could be committed; the previous valid file is retained.",
            code="DEADLINE_PASSED",
        )
    await c.audit.log(
        action=action,
        org_id=exam["org_id"],
        actor_id=user_id(student),
        actor_role="student",
        resource_type="submission",
        resource_id=submission["id"],
        exam_id=exam_id,
        timestamp=now,
        metadata={
            "version": submission["version"],
            "document_id": doc["id"],
            "sha256": doc["sha256"],
            "size": doc["size"],
            "filename": doc["filename"],
        },
    )
    return submission


async def get_submission_for_user(c: Any, submission_id: str, user: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    submission = await c.submissions.get(submission_id)
    if not submission or submission.get("org_id") != user.get("org_id"):
        raise NotFoundError("Submission not found.", code="SUBMISSION_NOT_FOUND")
    exam = await c.exams.get(submission["exam_id"])
    if not exam:
        raise NotFoundError("Exam for this submission was not found.", code="EXAM_NOT_FOUND")
    if user.get("role") == "student":
        if submission["student_id"] != user_id(user):
            raise NotFoundError("Submission not found.", code="SUBMISSION_NOT_FOUND")
    elif user.get("role") in {"teacher", "ai_service"}:
        await ensure_teacher_owns_exam(c, exam, user)
    else:
        raise PermissionDeniedError("You are not allowed to access this submission.")
    return submission, exam


async def get_submission_status(c: Any, exam_id: str, student: dict[str, Any]) -> SubmissionStatusOut:
    exam = await get_exam_for_user(c, exam_id, student)
    await ensure_student_enrolled(c, exam, student)
    now = c.clock.now()
    submission = await c.submissions.get_by_exam_student(exam_id, user_id(student))
    evaluation = await c.evaluations.get_by_exam_student(exam_id, user_id(student)) if submission else None
    run = await c.runs.get_by_submission(submission["id"]) if submission else None
    job = None
    if run and run.get("job_id"):
        job = await c.jobs.get(run["job_id"])
    can_replace = (
        exam["status"] == lc.OPEN
        and now < exam["deadline_at"]
        and (submission is None or submission.get("status") == "ACTIVE")
    )
    declared = lc.results_visible(exam["status"]) and (
        await c.results.get_by_exam_student(exam_id, user_id(student)) is not None
    )
    return SubmissionStatusOut(
        submission_id=(submission or {}).get("id"),
        exam_id=exam_id,
        status=(submission or {}).get("status") or "NOT_SUBMITTED",
        version=int((submission or {}).get("version") or 0),
        deadline_at=exam["deadline_at"],
        server_time=now,
        can_replace=can_replace,
        evaluation_status=(
            None if not evaluation else ("DECLARED" if declared else str(evaluation.get("status") or ""))
        ),
        result_declared=declared,
        job_status=(job or {}).get("status"),
    )


async def preview_submission(c: Any, submission_id: str, user: dict[str, Any]) -> dict[str, Any]:
    submission, _exam = await get_submission_for_user(c, submission_id, user)
    doc_id = submission.get("current_document_id")
    doc = await c.documents.get(doc_id) if doc_id else None
    if not doc or doc.get("status") == "DELETED":
        raise NotFoundError("No uploaded document is available for this submission.", code="SUBMISSION_DOCUMENT_MISSING")
    return await build_preview_payload(c, doc)


async def preview_submission_document(c: Any, submission_id: str, user: dict[str, Any]) -> dict[str, Any]:
    return await preview_submission(c, submission_id, user)


async def latest_submission_for_exam(c: Any, exam_id: str, student_id: str) -> dict[str, Any] | None:
    return await c.submissions.get_by_exam_student(exam_id, student_id)
