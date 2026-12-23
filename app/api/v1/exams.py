"""Exam, document, question, rubric, evaluation, result and archive endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.api.v1.uploads import document_response, read_upload
from app.auth.rbac import Permission
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.dependencies import get_container, get_current_user, require_permission
from app.domain import lifecycle as lc
from app.schemas.common import MessageResponse
from app.schemas.exam import (
    ExamCreate,
    ExamListResponse,
    ExamOut,
    ExamStudentOut,
    ExamUpdate,
    QuestionListResponse,
    QuestionsCorrectRequest,
)
from app.schemas.grading import (
    ApproveResponse,
    ArchiveRequest,
    ArchiveResponse,
    DeclareResultsRequest,
    DeclareResultsResponse,
    EvaluationListResponse,
    EvaluationOut,
    JobOut,
    ManualMarksResponse,
    MarksPatch,
    MyResultResponse,
    ResultOut,
    RubricApproveRequest,
    RubricListResponse,
    RubricOut,
    RubricUpdate,
)
from app.schemas.submission import DocumentOut, EvaluationStatusOut
from app.services import document_service, exam_service, lifecycle_service, result_service

logger = get_logger(__name__)

router = APIRouter(tags=["exams"])

EXAM_CREATE = require_permission(Permission.EXAM_CREATE)
EXAM_MANAGE = require_permission(Permission.EXAM_MANAGE)
DOCUMENT_UPLOAD = require_permission(Permission.DOCUMENT_UPLOAD)
RUBRIC_REVIEW = require_permission(Permission.RUBRIC_REVIEW)
EVALUATION_REVIEW = require_permission(Permission.EVALUATION_REVIEW)
RESULT_DECLARE = require_permission(Permission.RESULT_DECLARE)
EXAM_ARCHIVE = require_permission(Permission.EXAM_ARCHIVE)
EXAM_VIEW = require_permission(Permission.EXAM_VIEW_ASSIGNED)
RESULT_VIEW = require_permission(Permission.RESULT_VIEW_OWN)


async def _maybe_auto_prepare(c: Any, exam_id: str, user: dict[str, Any]) -> None:
    """Trigger teacher preparation as soon as both question paper and answer key exist."""
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("status") != lc.DRAFT:
        return
    if not (exam.get("question_paper_document_id") and exam.get("answer_key_document_id")):
        return
    try:
        await lifecycle_service.start_preparation(c, exam_id, user)
    except Exception as exc:  # preparation job/state machine will surface failure; upload itself is durable
        logger.warning("auto_prepare_failed", exam_id=exam_id, exc_type=type(exc).__name__)


# --------------------------------------------------------------------------- exam CRUD
@router.post("/exams", response_model=ExamOut, status_code=201, summary="Create a draft exam")
async def create_exam(
    payload: ExamCreate,
    user: dict[str, Any] = Depends(EXAM_CREATE),
    c: Any = Depends(get_container),
) -> ExamOut:
    return await exam_service.create_exam(c, payload, user)


@router.get("/exams", response_model=ExamListResponse, summary="List exams for the authenticated teacher")
async def list_teacher_exams(
    user: dict[str, Any] = Depends(EXAM_MANAGE),
    c: Any = Depends(get_container),
) -> ExamListResponse:
    return ExamListResponse(exams=await exam_service.list_teacher_exams(c, user))


@router.get("/exams/{exam_id}", response_model=ExamOut, summary="Get one exam (role-scoped)")
async def get_exam(
    exam_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> ExamOut:
    return await exam_service.get_exam(c, exam_id, user)


@router.patch("/exams/{exam_id}", response_model=ExamOut, summary="Update editable exam metadata/policy")
async def update_exam(
    exam_id: str,
    payload: ExamUpdate,
    user: dict[str, Any] = Depends(EXAM_MANAGE),
    c: Any = Depends(get_container),
) -> ExamOut:
    return await exam_service.update_exam(c, exam_id, payload, user)


@router.delete(
    "/exams/{exam_id}",
    response_model=MessageResponse,
    summary="Delete an unused DRAFT exam and its uploaded binaries",
)
async def delete_draft_exam(
    exam_id: str,
    user: dict[str, Any] = Depends(EXAM_MANAGE),
    c: Any = Depends(get_container),
) -> MessageResponse:
    result = await document_service.delete_draft_exam(c, exam_id, user)
    return MessageResponse(message="Draft exam deleted.", detail=result)


@router.get("/student/exams", response_model=list[ExamStudentOut], summary="List exams assigned to the authenticated student")
async def list_student_exams(
    user: dict[str, Any] = Depends(EXAM_VIEW),
    c: Any = Depends(get_container),
) -> list[ExamStudentOut]:
    return await exam_service.list_student_exams(c, user)


# --------------------------------------------------------------------------- documents
@router.post(
    "/exams/{exam_id}/question-paper",
    response_model=DocumentOut,
    status_code=201,
    summary="Upload or replace the question paper (DRAFT only)",
    description="Validates size, MIME/magic bytes, page limits and PDF/DOCX safety before storing the original in GridFS. Uploading both documents automatically starts teacher preparation.",
)
async def upload_question_paper(
    exam_id: str,
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(DOCUMENT_UPLOAD),
    c: Any = Depends(get_container),
) -> DocumentOut:
    filename, content_type, data = await read_upload(c, file)
    doc = await document_service.upload_exam_document(
        c, exam_id, user, kind="question_paper", filename=filename, content_type=content_type, data=data
    )
    await _maybe_auto_prepare(c, exam_id, user)
    return DocumentOut.model_validate(doc)


@router.post(
    "/exams/{exam_id}/answer-key",
    response_model=DocumentOut,
    status_code=201,
    summary="Upload or replace the official answer key (DRAFT only)",
    description="The answer key is confidential: it is never previewable by students and is only used inside teacher preparation and evaluation.",
)
async def upload_answer_key(
    exam_id: str,
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(DOCUMENT_UPLOAD),
    c: Any = Depends(get_container),
) -> DocumentOut:
    filename, content_type, data = await read_upload(c, file)
    doc = await document_service.upload_exam_document(
        c, exam_id, user, kind="answer_key", filename=filename, content_type=content_type, data=data
    )
    await _maybe_auto_prepare(c, exam_id, user)
    return DocumentOut.model_validate(doc)


@router.post(
    "/exams/{exam_id}/prepare",
    summary="Start teacher preparation explicitly (e.g. question paper without answer key)",
)
async def start_preparation(
    exam_id: str,
    user: dict[str, Any] = Depends(DOCUMENT_UPLOAD),
    c: Any = Depends(get_container),
) -> dict[str, Any]:
    exam, job = await lifecycle_service.start_preparation(c, exam_id, user)
    return {
        "exam": ExamOut.model_validate(await c.exams.get(exam_id) or exam).model_dump(mode="json"),
        "job": JobOut.model_validate(job).model_dump(mode="json"),
    }


@router.get(
    "/exams/{exam_id}/question-paper",
    summary="Preview the original question paper",
    description="Teachers assigned to the exam can preview any time after upload. Students can preview only while the exam is OPEN and before the deadline.",
)
async def preview_exam_paper(
    exam_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> Any:
    payload = await document_service.preview_exam_paper(c, exam_id, user)
    return document_response(payload)


@router.get(
    "/documents/{file_id}/preview",
    summary="Preview an authorised original document",
    description="Byte-for-byte original file preview. Students may only preview their own submission documents; teachers only documents of exams they are assigned to. Answer keys are never exposed to students.",
)
async def preview_document(
    file_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> Any:
    payload = await document_service.preview_document_by_file_id(c, file_id, user)
    return document_response(payload)


# --------------------------------------------------------------------------- questions
@router.get("/exams/{exam_id}/questions", response_model=QuestionListResponse, summary="List extracted questions (teacher)")
async def list_questions(
    exam_id: str,
    version: int | None = Query(default=None, ge=1),
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> QuestionListResponse:
    data = await exam_service.list_questions(c, exam_id, user, version=version)
    return QuestionListResponse.model_validate(data)


@router.post(
    "/exams/{exam_id}/questions/correct",
    response_model=QuestionListResponse,
    summary="Correct extracted questions (creates a new version)",
)
async def correct_questions(
    exam_id: str,
    payload: QuestionsCorrectRequest,
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> QuestionListResponse:
    data = await exam_service.correct_questions(c, exam_id, payload, user)
    return QuestionListResponse.model_validate(data)


# --------------------------------------------------------------------------- rubrics
@router.get("/exams/{exam_id}/rubrics", response_model=RubricListResponse, summary="List rubric versions for an exam (teacher)")
async def list_rubrics(
    exam_id: str,
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> RubricListResponse:
    return RubricListResponse(rubrics=await exam_service.list_rubrics(c, exam_id, user))


@router.get("/rubrics/{rubric_id}", response_model=RubricOut, summary="Get a rubric version (teacher)")
async def get_rubric(
    rubric_id: str,
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> RubricOut:
    return RubricOut.model_validate(await exam_service.get_rubric(c, rubric_id, user))


@router.patch("/rubrics/{rubric_id}", response_model=RubricOut, summary="Edit a proposed rubric before approval (teacher)")
async def update_rubric(
    rubric_id: str,
    payload: RubricUpdate,
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> RubricOut:
    return await exam_service.update_rubric(c, rubric_id, payload, user)


@router.post(
    "/rubrics/{rubric_id}/approve",
    response_model=ApproveResponse,
    summary="Approve a proposed rubric and release approved knowledge",
    description="Explicit teacher approval: activates the rubric, approves its knowledge chunks, transitions PREPARING -> READY and resumes the paused preparation graph.",
)
async def approve_rubric(
    rubric_id: str,
    payload: RubricApproveRequest,
    user: dict[str, Any] = Depends(RUBRIC_REVIEW),
    c: Any = Depends(get_container),
) -> ApproveResponse:
    return await exam_service.approve_rubric(c, rubric_id, payload, user)


# --------------------------------------------------------------------------- teacher monitoring / evaluations
@router.get(
    "/exams/{exam_id}/submissions",
    summary="List student submissions and evaluation summaries for an exam (teacher)",
)
async def list_exam_submissions(
    exam_id: str,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> dict[str, Any]:
    rows = await result_service.exam_submissions_overview(c, exam_id, user)
    return {"exam_id": exam_id, "students": rows}


@router.get(
    "/exams/{exam_id}/evaluation-status",
    response_model=EvaluationStatusOut,
    summary="Evaluation progress counts for an exam (teacher)",
)
async def evaluation_status(
    exam_id: str,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> EvaluationStatusOut:
    return await result_service.evaluation_status(c, exam_id, user)


@router.get("/exams/{exam_id}/evaluations", response_model=EvaluationListResponse, summary="List evaluations for an exam (teacher)")
async def list_evaluations(
    exam_id: str,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> EvaluationListResponse:
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("org_id") != user.get("org_id"):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    from app.services.access import ensure_teacher_owns_exam

    await ensure_teacher_owns_exam(c, exam, user)
    docs = await c.evaluations.list_by_exam(exam_id)
    return EvaluationListResponse(evaluations=[EvaluationOut.model_validate(d) for d in docs])


@router.get("/evaluations/{evaluation_id}", response_model=EvaluationOut, summary="Get one evaluation with question scores (teacher)")
async def get_evaluation(
    evaluation_id: str,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> EvaluationOut:
    evaluation = await c.evaluations.get(evaluation_id)
    if not evaluation or evaluation.get("org_id") != user.get("org_id"):
        raise NotFoundError("Evaluation not found.", code="EVALUATION_NOT_FOUND")
    exam = await c.exams.get(evaluation["exam_id"])
    if not exam:
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    from app.services.access import ensure_teacher_owns_exam

    await ensure_teacher_owns_exam(c, exam, user)
    return EvaluationOut.model_validate(evaluation)


@router.patch(
    "/evaluations/{evaluation_id}/marks",
    response_model=ManualMarksResponse,
    summary="Modify marks for one question with justification (teacher)",
    description="Per-question manual override with mandatory justification. Creates an immutable revision entry and audit log; resolves review flags when requested.",
)
async def patch_marks(
    evaluation_id: str,
    payload: MarksPatch,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> ManualMarksResponse:
    return await result_service.patch_manual_marks(c, evaluation_id, payload, user)


@router.post(
    "/exams/{exam_id}/declare-results",
    response_model=DeclareResultsResponse,
    summary="Explicitly declare results for an exam (teacher)",
    description="Publishes per-student results and notifications only after explicit confirmation, and only when every valid submission is evaluated and no unresolved review flags remain. Results are never published automatically.",
)
async def declare_results(
    exam_id: str,
    payload: DeclareResultsRequest,
    user: dict[str, Any] = Depends(RESULT_DECLARE),
    c: Any = Depends(get_container),
) -> DeclareResultsResponse:
    return await result_service.declare_results(c, exam_id, payload, user)


@router.get("/exams/{exam_id}/results", response_model=list[ResultOut], summary="List declared results for an exam (teacher)")
async def list_results(
    exam_id: str,
    user: dict[str, Any] = Depends(EVALUATION_REVIEW),
    c: Any = Depends(get_container),
) -> list[ResultOut]:
    docs = await result_service.list_results_for_exam(c, exam_id, user)
    return [ResultOut.model_validate(d) for d in docs]


@router.get(
    "/exams/{exam_id}/my-result",
    response_model=MyResultResponse,
    summary="View your own declared result",
    description="Returns the authenticated student's declared result (marks, rubric feedback, revision). Never exposes other students' results or unapproved grading data.",
)
async def my_result(
    exam_id: str,
    user: dict[str, Any] = Depends(RESULT_VIEW),
    c: Any = Depends(get_container),
) -> MyResultResponse:
    return await result_service.my_result(c, exam_id, user)


# --------------------------------------------------------------------------- archive
@router.post(
    "/exams/{exam_id}/archive",
    response_model=ArchiveResponse,
    summary="Archive an exam after its grievance window (teacher)",
    description="Requires an exam in GRIEVANCE_PERIOD past its grievance deadline with no open grievances. Purges raw files, knowledge chunks and checkpoints while retaining results and audit history.",
)
async def archive_exam(
    exam_id: str,
    payload: ArchiveRequest,
    user: dict[str, Any] = Depends(EXAM_ARCHIVE),
    c: Any = Depends(get_container),
) -> ArchiveResponse:
    if not payload.confirm:
        raise ValidationAppError("Archiving requires explicit confirmation.", code="CONFIRMATION_REQUIRED")
    result = await lifecycle_service.archive_exam(c, exam_id, user=user, now=c.clock.now(), notes=payload.notes)
    return ArchiveResponse.model_validate(
        {
            "exam_id": result["exam_id"],
            "status": result["status"],
            "deleted_files": result["deleted_files"],
            "deleted_chunks": result["deleted_chunks"],
            "deleted_checkpoints": result["deleted_checkpoints"],
            "retained_results": result["retained_results"],
            "audit_recorded": result["audit_recorded"],
        }
    )
