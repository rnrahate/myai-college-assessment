"""Standalone retrieval agent nodes (used for knowledge debugging and retrieval evaluation).

Retrieval is strictly scoped to one exam + knowledge version + approved chunks. External
Tavily search only runs when the exam policy allows it and the official key content is
insufficient.
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import get_graph_deps
from ai_engine.rag.retrieval import retrieve_question_evidence
from ai_engine.state.assessment_state import AssessmentState
from ai_engine.streaming import events as ev
from app.core.exceptions import NotFoundError


async def prepare_retrieval(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    c = deps.container
    exam = await c.exams.get(state.get("exam_id") or "")
    if not exam:
        raise NotFoundError("Exam not found for retrieval.")
    version = int(state.get("knowledge_version") or exam.get("knowledge_version") or 0)
    q_no = str(state.get("retrieval_q_no") or "")
    query = str(state.get("retrieval_query") or "")
    if q_no:
        q_docs = await c.questions.list_version(exam["id"], int(exam.get("questions_version") or 0))
        q_doc = next((q for q in q_docs if str(q["q_no"]) == q_no), None)
        if q_doc:
            query = query or str(q_doc.get("text") or "")
    return {
        "exam_id": exam["id"],
        "org_id": exam["org_id"],
        "subject_id": exam.get("subject_id"),
        "knowledge_version": version,
        "retrieval_q_no": q_no,
        "retrieval_query": query,
        "status": "retrieval_prepared",
        "completed_actions": [*state.get("completed_actions", []), "prepare_retrieval"],
    }


async def retrieve_evidence(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    c = deps.container
    exam = await c.exams.get(state["exam_id"])
    if not exam:
        raise NotFoundError("Exam not found during retrieval.")
    await deps.emit(
        ev.STAGE_EMBEDDINGS,
        ev.STATUS_STARTED,
        "Retrieving approved evidence within the frozen exam scope.",
    )
    result = await retrieve_question_evidence(
        deps,
        exam=exam,
        q_no=str(state.get("retrieval_q_no") or "0"),
        knowledge_version=int(state.get("knowledge_version") or 0),
        question_type="short_theory",
        question_text=str(state.get("retrieval_query") or ""),
        allow_external=True,
        top_k=4,
    )
    await deps.emit(
        ev.STAGE_EMBEDDINGS,
        ev.STATUS_COMPLETED,
        f"Retrieval returned {len(result.get('evidence') or [])} evidence item(s) via {result.get('vector_method') or 'direct lookup'}.",
        completed=len(result.get("evidence") or []),
        total=len(result.get("evidence") or []),
    )
    return {
        "retrieval_result": result,
        "status": "retrieval_complete",
        "warnings": [*(state.get("warnings") or []), *(result.get("warnings") or [])[:5]],
        "completed_actions": [*state.get("completed_actions", []), "retrieve_evidence"],
    }
