"""Grievance subgraph: independent re-score -> teacher decision interrupt -> revision.

    START -> begin_grievance -> rescore_disputed_question -> await_teacher_grievance_decision
          -> finalize_grievance -> END

No marks change without an explicit teacher decision delivered through the API.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.grievance import (
    await_teacher_grievance_decision,
    begin_grievance,
    finalize_grievance,
    rescore_disputed_question,
)
from ai_engine.state.assessment_state import AssessmentState


def build_grievance_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    builder.add_node("begin_grievance", begin_grievance)
    builder.add_node("rescore_disputed_question", rescore_disputed_question)
    builder.add_node("await_teacher_grievance_decision", await_teacher_grievance_decision)
    builder.add_node("finalize_grievance", finalize_grievance)
    builder.add_edge(START, "begin_grievance")
    builder.add_edge("begin_grievance", "rescore_disputed_question")
    builder.add_edge("rescore_disputed_question", "await_teacher_grievance_decision")
    builder.add_edge("await_teacher_grievance_decision", "finalize_grievance")
    builder.add_edge("finalize_grievance", END)
    return builder.compile(name="grievance_graph", checkpointer=checkpointer)


graph = build_grievance_graph()
