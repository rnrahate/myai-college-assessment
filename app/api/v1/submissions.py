"""Student submission endpoints: upload, replace before deadline, preview, status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.v1.uploads import document_response, read_upload
from app.auth.rbac import Permission
from app.dependencies import get_container, get_current_user, require_permission
from app.domain import lifecycle as lc
from app.schemas.submission import SubmissionOut, SubmissionStatusOut
from app.services import submission_service
from app.services.access import user_id

router = APIRouter(tags=["submissions"])

SUBMISSION_UPLOAD = require_permission(Permission.SUBMISSION_UPLOAD)


@router.post(
    "/exams/{exam_id}/submissions",
    response_model=SubmissionOut,
    status_code=201,
    summary="Upload your answer sheet for an open exam (student)",
    description="Validates the file (size, MIME, magic bytes, page limits) and commits it atomically. Prior valid uploads are preserved; replacements are allowed until the server-confirmed UTC deadline.",
)
async def upload_submission(
    exam_id: str,
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(SUBMISSION_UPLOAD),
    c: Any = Depends(get_container),
) -> SubmissionOut:
    filename, content_type, data = await read_upload(c, file)
    submission = await submission_service.upload_submission(
        c, exam_id, user, filename=filename, content_type=content_type, data=data
    )
    return SubmissionOut.model_validate(submission)


@router.put(
    "/submissions/{submission_id}",
    response_model=SubmissionOut,
    summary="Replace your current submission file before the deadline (student)",
    description="Same validation and atomic pointer swap as a fresh upload. Rejected after the deadline or once the submission is frozen; the previous valid file is retained on any rejection.",
)
async def replace_submission(
    submission_id: str,
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(SUBMISSION_UPLOAD),
    c: Any = Depends(get_container),
) -> SubmissionOut:
    existing, exam = await submission_service.get_submission_for_user(c, submission_id, user)
    if existing.get("student_id") != user_id(user):
        from app.core.exceptions import PermissionDeniedError

        raise PermissionDeniedError("You may only replace your own submission.", code="SUBMISSION_ACCESS_DENIED")
    filename, content_type, data = await read_upload(c, file)
    submission = await submission_service.upload_submission(
        c,
        exam["id"],
        user,
        filename=filename,
        content_type=content_type,
        data=data,
        expected_submission_id=submission_id,
    )
    return SubmissionOut.model_validate(submission)


@router.get(
    "/submissions/{submission_id}",
    response_model=SubmissionOut,
    summary="Get a submission you are authorised to view",
)
async def get_submission(
    submission_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> SubmissionOut:
    submission, _exam = await submission_service.get_submission_for_user(c, submission_id, user)
    return SubmissionOut.model_validate(submission)


@router.get(
    "/submissions/{submission_id}/preview",
    summary="Preview the original uploaded answer sheet",
    description="Byte-for-byte original document (PDF/PNG/JPEG inline, DOCX as download). Students may preview only their own submissions; teachers only submissions for exams they are assigned to.",
)
async def preview_submission(
    submission_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> Any:
    payload = await submission_service.preview_submission(c, submission_id, user)
    return document_response(payload)


@router.get(
    "/submissions/{submission_id}/status",
    response_model=SubmissionStatusOut,
    summary="Submission and evaluation processing status",
)
async def submission_status(
    submission_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> SubmissionStatusOut:
    submission, exam = await submission_service.get_submission_for_user(c, submission_id, user)
    if user.get("role") == "student":
        return await submission_service.get_submission_status(c, exam["id"], user)
    now = c.clock.now()
    evaluation = await c.evaluations.get_by_exam_student(exam["id"], submission["student_id"])
    run = await c.runs.get_by_submission(submission["id"])
    job = await c.jobs.get(run["job_id"]) if run and run.get("job_id") else None
    result = await c.results.get_by_exam_student(exam["id"], submission["student_id"]) if lc.results_visible(exam["status"]) else None
    return SubmissionStatusOut(
        submission_id=submission["id"],
        exam_id=exam["id"],
        status=submission.get("status") or "NOT_SUBMITTED",
        version=int(submission.get("version") or 0),
        deadline_at=exam["deadline_at"],
        server_time=now,
        can_replace=False,
        evaluation_status=("DECLARED" if result else (evaluation or {}).get("status")),
        result_declared=result is not None,
        job_status=(job or {}).get("status"),
    )
