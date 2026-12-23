"""Exam schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from app.schemas.common import APIModel, ORMModel, UTCDateTime

ExamStatus = Literal[
    "DRAFT",
    "PREPARING",
    "READY",
    "OPEN",
    "CLOSED",
    "EVALUATING",
    "REVIEW_PENDING",
    "RESULTS_DECLARED",
    "GRIEVANCE_PERIOD",
    "ARCHIVED",
]


class ExamPolicy(APIModel):
    allow_tavily: bool = False
    rounding: Literal["none", "nearest_0.25", "nearest_0.5", "nearest_1"] = "nearest_0.5"
    negative_marking: bool = False
    passing_percentage: float | None = Field(default=None, ge=0, le=100)
    instructions_for_evaluator: str = Field(default="", max_length=2000)


class ExamCreate(APIModel):
    subject_id: str
    class_id: str
    title: str = Field(min_length=3, max_length=200)
    exam_type: str = Field(default="assignment", max_length=40)
    max_marks: float = Field(gt=0, le=1000)
    instructions: str = Field(default="", max_length=5000)
    opens_at: UTCDateTime
    deadline_at: UTCDateTime
    grievance_deadline_at: UTCDateTime
    policy: ExamPolicy = Field(default_factory=ExamPolicy)

    @model_validator(mode="after")
    def _dates(self) -> ExamCreate:
        if not (self.opens_at < self.deadline_at < self.grievance_deadline_at):
            raise ValueError("Dates must satisfy opens_at < deadline_at < grievance_deadline_at.")
        return self


class ExamUpdate(APIModel):
    title: str | None = Field(default=None, min_length=3, max_length=200)
    exam_type: str | None = Field(default=None, max_length=40)
    instructions: str | None = Field(default=None, max_length=5000)
    opens_at: UTCDateTime | None = None
    deadline_at: UTCDateTime | None = None
    grievance_deadline_at: UTCDateTime | None = None
    policy: ExamPolicy | None = None
    tavily_enabled: bool | None = None


class ExamOut(ORMModel):
    id: str
    org_id: str
    subject_id: str
    class_id: str
    title: str
    exam_type: str
    max_marks: float
    instructions: str = ""
    opens_at: UTCDateTime
    deadline_at: UTCDateTime
    grievance_deadline_at: UTCDateTime
    policy: dict[str, Any] = Field(default_factory=dict)
    status: str
    created_by: str
    created_at: UTCDateTime
    updated_at: UTCDateTime
    question_paper_file_id: str | None = None
    answer_key_file_id: str | None = None
    question_paper_document_id: str | None = None
    answer_key_document_id: str | None = None
    active_rubric_id: str | None = None
    rubric_version: int = 0
    questions_version: int = 0
    knowledge_version: int = 0
    validation_warnings: list[str] = Field(default_factory=list)
    opened_at: UTCDateTime | None = None
    closed_at: UTCDateTime | None = None
    results_declared_at: UTCDateTime | None = None
    archived_at: UTCDateTime | None = None
    tavily_enabled: bool = False
    preparation_job_id: str | None = None


class ExamStudentOut(ORMModel):
    id: str
    title: str
    exam_type: str
    subject_id: str
    max_marks: float
    instructions: str = ""
    opens_at: UTCDateTime
    deadline_at: UTCDateTime
    grievance_deadline_at: UTCDateTime
    status: str
    has_question_paper: bool = False
    submission_id: str | None = None
    submission_status: str | None = None
    result_declared: bool = False


class ExamListResponse(APIModel):
    exams: list[ExamOut]


class QuestionOut(ORMModel):
    id: str
    q_no: str
    parent_q_no: str | None = None
    text: str
    max_marks: float
    question_type: str = "short_theory"
    optional: bool = False
    optional_group: str | None = None
    answer_text: str | None = None
    accepted_answers: list[str] = Field(default_factory=list)
    source_refs: list[dict[str, Any]] = Field(default_factory=list)
    version: int = 1
    order: int = 0


class QuestionListResponse(APIModel):
    questions: list[QuestionOut]
    version: int
    validation_warnings: list[str] = Field(default_factory=list)


class QuestionCorrection(APIModel):
    q_no: str
    text: str | None = Field(default=None, max_length=10000)
    max_marks: float | None = Field(default=None, gt=0, le=1000)
    answer_text: str | None = Field(default=None, max_length=10000)
    accepted_answers: list[str] | None = None
    question_type: str | None = None
    optional: bool | None = None


class QuestionsCorrectRequest(APIModel):
    questions: list[QuestionCorrection] = Field(min_length=1)
