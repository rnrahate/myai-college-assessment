"""Shared LangGraph state schema for the master graph and all subgraphs.

Design rules:
- State contains identifiers, version info, counters, flags, small summaries and
  artifact references only. Raw documents, OCR text, full student answers and
  embeddings live in MongoDB artifacts/collections referenced by ID.
- Fields are plain values updated explicitly per node (no implicit accumulation),
  so checkpoint resume never duplicates entries.
"""

from __future__ import annotations

from typing import Any, TypedDict


class AssessmentState(TypedDict, total=False):
    # ---- routing & identity ----
    entry_mode: str
    workflow_id: str
    thread_id: str
    job_id: str
    org_id: str
    exam_id: str
    subject_id: str
    student_id: str
    submission_id: str
    evaluation_run_id: str
    evaluation_id: str
    grievance_id: str
    document_id: str
    document_kind: str  # question_paper | answer_key | submission

    # ---- frozen versions / policy ----
    rubric_id: str
    rubric_version: int
    knowledge_version: int
    questions_version: int
    exam_max_marks: float
    rounding_policy: str
    tavily_enabled: bool

    # ---- control / status ----
    status: str
    approval_status: str
    completed_actions: list[str]
    pending_actions: list[str]
    error: dict[str, Any] | None
    counters: dict[str, int]
    provider_calls: list[dict[str, Any]]

    # ---- document extraction ----
    page_count: int
    pages_done: dict[str, Any]
    ocr_pending_pages: list[int]
    extraction_artifact_id: str
    extraction_summary: dict[str, Any]
    needs_review_reasons: list[str]
    warnings: list[str]
    # ---- OCR fallback & cost tracking (additive, checkpoint-safe) ----
    current_ocr_provider: str
    attempted_ocr_providers: list[str]
    ocr_provider_attempts: dict[str, int]
    ocr_provider_retries: dict[str, int]
    ocr_successful_pages: list[int]
    ocr_failed_pages: list[int]
    ocr_fallback_reason: str
    ocr_errors: list[dict[str, Any]]
    ocr_input_tokens: int
    ocr_output_tokens: int
    ocr_credits_used: float
    ocr_estimated_cost_usd: float
    ocr_latency_ms: int
    ocr_final_provider: str

    # ---- teacher preparation ----
    question_paper_document_id: str
    answer_key_document_id: str
    question_paper_extraction_id: str
    answer_key_extraction_id: str
    question_paper_summary: dict[str, Any]
    answer_key_summary: dict[str, Any]
    questions_artifact_id: str
    questions_count: int
    validation_warnings: list[str]
    total_detected_marks: float
    knowledge_build: dict[str, Any]
    rubric_artifact_id: str
    rubric_proposed_id: str
    rubric_proposed_version: int
    rubric_generation: dict[str, Any]
    decision: dict[str, Any] | None

    # ---- mapping / evidence ----
    mapped_answers_artifact_id: str
    mapped_count: int
    mapping_warnings: list[str]
    evidence_artifact_id: str
    evidence_map: dict[str, Any]

    # ---- evaluation ----
    questions: list[dict[str, Any]]
    question_index: int
    question_scores: dict[str, Any]
    question_attempts: dict[str, int]
    scoring_flags: list[str]
    grading_mode: str
    total_marks: float
    max_marks: float
    evaluation_status: str
    evaluation_completed: bool
    feedback_done: bool
    verification_problems: list[str]
    extraction_text_available: bool
    ocr_uncertain: bool

    # ---- grievance ----
    disputed_q_no: str
    recommendation: dict[str, Any] | None
    resolution_applied: bool

    # ---- standalone retrieval ----
    retrieval_query: str
    retrieval_q_no: str
    retrieval_result: dict[str, Any]


def new_state(**kwargs: Any) -> AssessmentState:
    base: dict[str, Any] = {
        "completed_actions": [],
        "pending_actions": [],
        "warnings": [],
        "needs_review_reasons": [],
        "provider_calls": [],
        "counters": {},
        "pages_done": {},
    }
    base.update(kwargs)
    return base  # type: ignore[return-value]
