"""Rubric, evaluation, result and grievance schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.schemas.common import APIModel, ORMModel, UTCDateTime


class RubricLevel(APIModel):
    level_id: str
    label: str
    description: str
    awarded_fraction: float = Field(ge=0.0, le=1.0)


class RubricCriterion(APIModel):
    criterion_id: str
    description: str
    max_marks: float = Field(gt=0)
    levels: list[RubricLevel] = Field(min_length=2)


class RubricQuestion(APIModel):
    q_no: str
    max_marks: float = Field(gt=0)
    question_type: str = "short_theory"
    criteria: list[RubricCriterion] = Field(min_length=1)
    reference_answer: str = ""
    accepted_alternatives: list[str] = Field(default_factory=list)
    source_refs: list[dict[str, Any]] = Field(default_factory=list)
    optional: bool = False
    optional_group: str | None = None


class RubricOut(ORMModel):
    id: str
    exam_id: str
    org_id: str
    version: int
    status: str
    questions: list[dict[str, Any]] = Field(default_factory=list)
    total_marks: float = 0
    validation_warnings: list[str] = Field(default_factory=list)
    generator_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: UTCDateTime
    updated_at: UTCDateTime | None = None
    approved_by: str | None = None
    approved_at: UTCDateTime | None = None
    notes: str = ""


class RubricListResponse(APIModel):
    rubrics: list[RubricOut]


class RubricUpdate(APIModel):
    questions: list[RubricQuestion] | None = None
    notes: str | None = Field(default=None, max_length=2000)


class RubricApproveRequest(APIModel):
    notes: str = Field(default="", max_length=2000)


class ApproveResponse(APIModel):
    rubric: RubricOut
    exam_status: str
    exam_ready: bool


class CriterionScoreOut(APIModel):
    criterion_id: str
    awarded_marks: float
    max_marks: float
    level_id: str | None = None
    level_label: str | None = None
    evidence: str = ""
    confidence: float | None = None
    source_refs: list[dict[str, Any]] = Field(default_factory=list)


class QuestionScoreOut(APIModel):
    q_no: str
    question_id: str | None = None
    max_marks: float
    awarded_marks: float
    criteria: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "AUTO"
    feedback: str = ""
    flags: list[str] = Field(default_factory=list)
    verification: dict[str, Any] | None = None
    scoring_method: str = ""
    student_answer_preview: str = ""
    source_refs: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationOut(ORMModel):
    id: str
    exam_id: str
    org_id: str
    submission_id: str
    student_id: str
    evaluation_run_id: str
    status: str
    total_marks: float = 0
    max_marks: float = 0
    percentage: float = 0
    question_scores: list[dict[str, Any]] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    overall_feedback: str = ""
    revision: int = 1
    revisions: list[dict[str, Any]] = Field(default_factory=list)
    reviewed_by: str | None = None
    reviewed_at: UTCDateTime | None = None
    created_at: UTCDateTime
    updated_at: UTCDateTime | None = None


class EvaluationListResponse(APIModel):
    evaluations: list[EvaluationOut]


class MarksPatch(APIModel):
    """Teacher manual mark modification. Marks are per-question (optionally per-criterion)."""

    q_no: str
    awarded_marks: float | None = Field(default=None, ge=0)
    criterion_marks: dict[str, float] | None = None
    justification: str = Field(min_length=5, max_length=2000)
    resolve_flag: bool = True


class ManualMarksResponse(APIModel):
    evaluation: EvaluationOut


class StudentResultQuestion(APIModel):
    q_no: str
    max_marks: float
    awarded_marks: float
    feedback: str = ""
    criteria: list[dict[str, Any]] = Field(default_factory=list)


class ResultOut(ORMModel):
    id: str
    exam_id: str
    org_id: str
    student_id: str
    evaluation_id: str | None = None
    status: str
    total_marks: float | None = None
    max_marks: float | None = None
    percentage: float | None = None
    question_scores: list[dict[str, Any]] = Field(default_factory=list)
    overall_feedback: str = ""
    revision: int = 1
    declared_by: str | None = None
    declared_at: UTCDateTime | None = None
    updated_at: UTCDateTime | None = None


class MyResultResponse(APIModel):
    exam_id: str
    exam_title: str
    status: str
    result: ResultOut | None = None


class DeclareResultsRequest(APIModel):
    confirm: bool = Field(description="Must be true to explicitly declare results")
    notes: str = Field(default="", max_length=2000)


class DeclareResultsResponse(APIModel):
    exam_id: str
    exam_status: str
    declared_count: int
    absent_count: int
    notified_students: int


class GrievanceCreate(APIModel):
    exam_id: str
    q_no: str
    reason: str = Field(min_length=10, max_length=3000)


class GrievanceResolveRequest(APIModel):
    decision: Literal["UPHELD", "REJECTED"]
    revised_marks: float | None = Field(default=None, ge=0)
    justification: str = Field(min_length=5, max_length=3000)


class GrievanceOut(ORMModel):
    id: str
    org_id: str
    exam_id: str
    student_id: str
    q_no: str
    question_id: str
    reason: str
    status: str
    original_marks: float | None = None
    revised_marks: float | None = None
    ai_recommendation: dict[str, Any] | None = None
    resolution: dict[str, Any] | None = None
    revisions: list[dict[str, Any]] = Field(default_factory=list)
    created_at: UTCDateTime
    updated_at: UTCDateTime | None = None
    resolved_by: str | None = None


class GrievanceListResponse(APIModel):
    grievances: list[GrievanceOut]


class NotificationOut(ORMModel):
    id: str
    user_id: str
    type: str
    title: str
    body: str
    data: dict[str, Any] = Field(default_factory=dict)
    read: bool = False
    created_at: UTCDateTime
    read_at: UTCDateTime | None = None


class NotificationListResponse(APIModel):
    notifications: list[NotificationOut]
    unread: int


class JobOut(ORMModel):
    id: str
    org_id: str
    exam_id: str | None = None
    type: str
    status: str
    ref_id: str | None = None
    idempotency_key: str
    attempts: int = 0
    max_attempts: int = 3
    next_attempt_at: UTCDateTime | None = None
    lease_expires_at: UTCDateTime | None = None
    last_error: dict[str, Any] | None = None
    result_summary: dict[str, Any] | None = None
    created_at: UTCDateTime
    updated_at: UTCDateTime | None = None
    completed_at: UTCDateTime | None = None


class JobStatusResponse(APIModel):
    job: JobOut
    latest_seq: int
    events: list[dict[str, Any]] = Field(default_factory=list)


class TeacherDashboardOut(APIModel):
    teacher_id: str
    org_id: str
    class_count: int
    exam_counts_by_status: dict[str, int]
    pending_review_exams: list[dict[str, Any]] = Field(default_factory=list)
    unread_notifications: int
    recent_exams: list[dict[str, Any]] = Field(default_factory=list)


class StudentDashboardOut(APIModel):
    student_id: str
    org_id: str
    class_count: int
    open_exams: list[dict[str, Any]] = Field(default_factory=list)
    upcoming_exams: list[dict[str, Any]] = Field(default_factory=list)
    declared_results: list[dict[str, Any]] = Field(default_factory=list)
    open_grievances: int
    unread_notifications: int


class ArchiveRequest(APIModel):
    confirm: bool = Field(description="Must be true to archive the exam")
    notes: str = Field(default="", max_length=2000)


class ArchiveResponse(APIModel):
    exam_id: str
    status: str
    deleted_files: int
    deleted_chunks: int
    deleted_checkpoints: int
    retained_results: int
    audit_recorded: bool


class AuditLogOut(ORMModel):
    id: str
    action: str
    org_id: str | None = None
    actor_id: str | None = None
    actor_role: str | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    exam_id: str | None = None
    timestamp: UTCDateTime
    metadata: dict[str, Any] = Field(default_factory=dict)
