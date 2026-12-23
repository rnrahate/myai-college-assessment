"""Compile the production graph set with a shared checkpointer."""

from __future__ import annotations

from typing import Any

from ai_engine.graphs.document_graph import build_document_graph
from ai_engine.graphs.evaluation_graph import build_evaluation_graph
from ai_engine.graphs.feedback_graph import build_feedback_graph
from ai_engine.graphs.grievance_graph import build_grievance_graph
from ai_engine.graphs.master_graph import build_master_graph
from ai_engine.graphs.retrieval_graph import build_retrieval_graph
from ai_engine.graphs.teacher_graph import build_teacher_graph

_BUILDERS = {
    "master": build_master_graph,
    "teacher": build_teacher_graph,
    "document": build_document_graph,
    "retrieval": build_retrieval_graph,
    "evaluation": build_evaluation_graph,
    "feedback": build_feedback_graph,
    "grievance": build_grievance_graph,
}


def build_graph_set(*, checkpointer: Any | None = None, only: list[str] | None = None) -> dict[str, Any]:
    """Return {workflow_name: compiled_graph}. Each top-level graph shares the checkpointer."""
    names = list(only) if only else list(_BUILDERS.keys())
    out: dict[str, Any] = {}
    for name in names:
        if name not in _BUILDERS:
            raise KeyError(f"Unknown workflow graph: {name}")
        out[name] = _BUILDERS[name](checkpointer=checkpointer)
    return out
