"""Document, submission and progress schemas."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from app.schemas.common import APIModel, ORMModel, UTCDateTime


class DocumentOut(ORMModel):
    id: str
    org_id: str
    exam_id: str | None = None
    kind: str
    owner_id: str
    file_id: str
    filename: str
    content_type: str
    size: int
    sha256: str
    pages: int = 1
    status: str
    version: int = 1
    uploaded_at: UTCDateTime


class SubmissionOut(ORMModel):
    id: str
    org_id: str
    exam_id: str
    student_id: str
    current_document_id: str | None = None
    current_file_id: str | None = None
    version: int = 0
    status: str
    uploaded_at: UTCDateTime | None = None
    updated_at: UTCDateTime | None = None
    frozen_at: UTCDateTime | None = None
    frozen_version: int | None = None


class SubmissionStatusOut(APIModel):
    submission_id: str | None = None
    exam_id: str
    status: str
    version: int = 0
    deadline_at: UTCDateTime
    server_time: UTCDateTime
    can_replace: bool
    evaluation_status: str | None = None
    result_declared: bool = False
    job_status: str | None = None


class EvaluationStatusOut(APIModel):
    exam_id: str
    exam_status: str
    total_students: int
    submissions_received: int
    absent_recorded: int
    runs_total: int
    runs_pending: int
    runs_running: int
    runs_completed: int
    runs_needs_review: int
    runs_failed: int
    evaluations_auto_graded: int
    evaluations_needs_review: int
    evaluations_reviewed: int
    students: list[dict[str, Any]] = Field(default_factory=list)


class ProgressEventOut(APIModel):
    seq: int
    event_id: str | None = None
    job_id: str
    workflow_id: str | None = None
    exam_id: str | None = None
    stage: str
    status: str
    message: str
    timestamp: str | None = None
    completed: int | None = None
    total: int | None = None
    retryable: bool | None = None
    terminal: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)
