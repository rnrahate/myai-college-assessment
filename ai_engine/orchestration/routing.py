"""Workflow routing table and thread-id conventions.

The supervisor (LLM classification) chooses an `entry_mode`; Python maps that mode to a
logical subgraph deterministically. Model IDs/routes never come from free text.
"""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ValidationAppError

ENTRY_ROUTES: tuple[str, ...] = (
    "teacher_preparation",
    "student_processing",
    "evaluation",
    "demo",
    "document_processing",
    "retrieval",
    "feedback",
    "grievance",
)

ROUTE_TO_NODE: dict[str, str] = {
    "teacher_preparation": "teacher_graph",
    "student_processing": "evaluation_graph",
    "evaluation": "evaluation_graph",
    "demo": "evaluation_graph",
    "document_processing": "document_graph",
    "retrieval": "retrieval_graph",
    "feedback": "feedback_graph",
    "grievance": "grievance_graph",
}

SUPERVISOR_MODES: tuple[str, ...] = (
    "teacher_preparation",
    "student_processing",
    "retrieval",
    "feedback",
    "grievance",
    "document_processing",
)

WORKFLOW_NAMES: tuple[str, ...] = (
    "master",
    "teacher",
    "document",
    "retrieval",
    "evaluation",
    "feedback",
    "grievance",
)

# Human-readable descriptions used by the optional supervisor classification task.
ROUTE_DESCRIPTIONS: dict[str, str] = {
    "teacher_preparation": "Prepare an exam from uploaded question paper and answer key: extract, format questions, index knowledge, propose a rubric.",
    "student_processing": "Grade a student's frozen submission: extract answers, map, score with the approved rubric, verify and write feedback.",
    "retrieval": "Retrieve approved knowledge evidence for a question within one exam scope.",
    "feedback": "Generate constructive per-question feedback for an existing evaluation.",
    "grievance": "Independently re-score one disputed question and await a teacher decision.",
    "document_processing": "Extract text from one uploaded document using native extraction with adaptive OCR fallback.",
}

# Cold-path guard: classification hints the supervisor can only pick an allow-listed mode.
DEFAULT_ENTRY_MODE = "evaluation"


def resolve_entry(value: Any, *, default: str | None = DEFAULT_ENTRY_MODE) -> str:
    mode = str(value).strip().lower() if value is not None else ""
    if not mode:
        if default is None:
            raise ValidationAppError("entry_mode is required.")
        return default
    if mode not in ROUTE_TO_NODE:
        raise ValidationAppError(
            f"Unsupported entry_mode '{value}'.",
            details={"allowed": sorted(ROUTE_TO_NODE.keys())},
        )
    return mode


def thread_id_for(workflow: str, state: dict[str, Any]) -> str:
    """Deterministic checkpoint thread per workflow unit (idempotent across retries)."""
    exam_id = state.get("exam_id") or "none"
    workflow_id = state.get("workflow_id") or state.get("job_id") or "adhoc"
    if workflow == "teacher":
        return f"teacher:{exam_id}"
    if workflow == "evaluation":
        return f"eval:{state.get('evaluation_run_id') or workflow_id}"
    if workflow == "grievance":
        return f"grievance:{state.get('grievance_id') or workflow_id}"
    if workflow == "feedback":
        return f"feedback:{state.get('evaluation_id') or workflow_id}"
    if workflow == "document":
        return f"document:{workflow_id}"
    if workflow == "retrieval":
        return f"retrieval:{workflow_id}"
    if workflow == "master":
        return f"master:{workflow_id}"
    raise ValidationAppError(f"Unknown workflow '{workflow}'.")
