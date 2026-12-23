"""Standalone retrieval subgraph: START -> prepare_retrieval -> retrieve_evidence -> END."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.retrieval_agent import prepare_retrieval, retrieve_evidence
from ai_engine.state.assessment_state import AssessmentState


def build_retrieval_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    builder.add_node("prepare_retrieval", prepare_retrieval)
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_edge(START, "prepare_retrieval")
    builder.add_edge("prepare_retrieval", "retrieve_evidence")
    builder.add_edge("retrieve_evidence", END)
    return builder.compile(name="retrieval_graph", checkpointer=checkpointer)


graph = build_retrieval_graph()
