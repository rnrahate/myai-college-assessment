"""Feedback subgraph: START -> begin_feedback -> generate_feedback -> END."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.feedback import begin_feedback, generate_feedback
from ai_engine.state.assessment_state import AssessmentState


def build_feedback_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    builder.add_node("begin_feedback", begin_feedback)
    builder.add_node("generate_feedback", generate_feedback)
    builder.add_edge(START, "begin_feedback")
    builder.add_edge("begin_feedback", "generate_feedback")
    builder.add_edge("generate_feedback", END)
    return builder.compile(name="feedback_graph", checkpointer=checkpointer)


graph = build_feedback_graph()
