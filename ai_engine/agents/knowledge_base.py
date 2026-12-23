"""Knowledge base node: build versioned, question-aware chunks and CPU embeddings."""

from __future__ import annotations

from typing import Any

from ai_engine.deps import get_graph_deps
from ai_engine.rag.indexing import build_exam_knowledge_index
from ai_engine.state.assessment_state import AssessmentState
from ai_engine.streaming import events as ev
from app.core.exceptions import ValidationAppError


async def build_knowledge(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    c = deps.container
    exam_id = state["exam_id"]
    exam = await c.exams.get(exam_id)
    if not exam:
        raise ValidationAppError("Exam not found during knowledge indexing.")
    qart = await deps.artifacts.get(state.get("questions_artifact_id") or "")
    if qart is None:
        raise ValidationAppError("Questions artifact missing before knowledge indexing.")
    questions = qart.get("questions") or []
    existing = await c.knowledge.list_for_exam(exam_id)
    version = max([int(k.get("knowledge_version") or 0) for k in existing] or [0]) + 1
    await deps.emit(
        ev.STAGE_EMBEDDINGS,
        ev.STATUS_STARTED,
        f"Building question-aware knowledge chunks (version {version}) and CPU embeddings.",
        total=len(questions),
    )
    result = await build_exam_knowledge_index(deps, exam=exam, questions=questions, version=version)
    now = deps.clock.now()
    await c.exams.update_fields(exam_id, {"knowledge_version": version}, now)
    await deps.emit(
        ev.STAGE_EMBEDDINGS,
        ev.STATUS_COMPLETED,
        f"Indexed {result['chunks']} knowledge chunk(s) with {result['embedding_model']} (384-d, {result['mode']}).",
        completed=len(questions),
        total=len(questions),
        knowledge_version=version,
        mode=result["mode"],
    )
    return {
        "knowledge_version": version,
        "knowledge_build": {**result, "status": "proposed_unapproved"},
        "warnings": [*(state.get("warnings") or []), *(result.get("warnings") or [])],
        "completed_actions": [*state.get("completed_actions", []), f"build_knowledge:v{version}"],
    }
