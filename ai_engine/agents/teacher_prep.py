"""Teacher preparation state-selection nodes (glue between document subgraph and formatting).

The teacher preparation graph reuses the document subgraph twice (question paper, then
answer key). These small nodes load the exam's uploaded document references and record
each extraction summary without keeping raw document text in graph state.
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import get_graph_deps
from ai_engine.state.assessment_state import AssessmentState
from ai_engine.streaming import events as ev
from app.core.exceptions import NotFoundError, ValidationAppError


async def _load_exam(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    exam = await deps.container.exams.get(state.get("exam_id") or "")
    if not exam:
        raise NotFoundError("Exam not found for teacher preparation.")
    return exam


async def select_question_paper(state: AssessmentState) -> dict[str, Any]:
    exam = await _load_exam(state)
    qp_doc_id = exam.get("question_paper_document_id")
    if not qp_doc_id:
        raise ValidationAppError("Upload the question paper before starting teacher preparation.")
    return {
        "entry_mode": "teacher_preparation",
        "exam_id": exam["id"],
        "org_id": exam["org_id"],
        "subject_id": exam.get("subject_id"),
        "question_paper_document_id": qp_doc_id,
        "document_id": qp_doc_id,
        "document_kind": "question_paper",
        "ocr_pending_pages": [],
        "pages_done": {},
        "extraction_artifact_id": "",
        "needs_review_reasons": [],
        "status": "extracting_question_paper",
        "completed_actions": [*state.get("completed_actions", []), "select_question_paper"],
    }


async def record_question_paper(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    summary = dict(state.get("extraction_summary") or {})
    unresolved = summary.get("unresolved_pages") or []
    if unresolved:
        message = (
            f"Question paper: {summary.get('total_pages', 0)} page(s) processed, "
            f"{len(unresolved)} unreadable (flagged for review); processing official answer key."
        )
    else:
        message = (
            f"Question paper extracted ({summary.get('total_pages', 0)} page(s)); "
            "processing official answer key."
        )
    await deps.emit(
        ev.STAGE_QUESTIONS,
        ev.STATUS_PROGRESS,
        message,
        completed=0,
        total=3,
    )
    return {
        "question_paper_document_id": state.get("document_id") or state.get("question_paper_document_id"),
        "question_paper_extraction_id": state.get("extraction_artifact_id"),
        "question_paper_summary": summary,
        "warnings": [*(state.get("warnings") or []), *(summary.get("warnings") or [])[:5]],
        "completed_actions": [*state.get("completed_actions", []), "extract_question_paper"],
    }


async def select_answer_key(state: AssessmentState) -> dict[str, Any]:
    exam = await _load_exam(state)
    ak_doc_id = exam.get("answer_key_document_id")
    if not ak_doc_id:
        return {
            "document_id": "",
            "answer_key_document_id": "",
            "answer_key_extraction_id": "",
            "answer_key_summary": {"missing": True, "total_pages": 0, "needs_review": True},
            "warnings": [
                *(state.get("warnings") or []),
                "No official answer key uploaded; rubric reference answers will be limited and teacher review is required.",
            ],
            "completed_actions": [*state.get("completed_actions", []), "select_answer_key:missing"],
        }
    return {
        "document_id": ak_doc_id,
        "answer_key_document_id": ak_doc_id,
        "document_kind": "answer_key",
        "ocr_pending_pages": [],
        "pages_done": {},
        "extraction_artifact_id": "",
        "needs_review_reasons": [],
        "completed_actions": [*state.get("completed_actions", []), "select_answer_key"],
    }


def route_answer_key(state: AssessmentState) -> str:
    return "extract_answer_key" if state.get("document_id") else "format_questions"


async def record_answer_key(state: AssessmentState) -> dict[str, Any]:
    summary = dict(state.get("extraction_summary") or {})
    return {
        "answer_key_document_id": state.get("document_id") or state.get("answer_key_document_id"),
        "answer_key_extraction_id": state.get("extraction_artifact_id"),
        "answer_key_summary": summary,
        "warnings": [*(state.get("warnings") or []), *(summary.get("warnings") or [])[:5]],
        "completed_actions": [*state.get("completed_actions", []), "extract_answer_key"],
    }
