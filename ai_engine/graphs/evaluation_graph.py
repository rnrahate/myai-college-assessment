"""Evaluation subgraph: extraction -> mapping -> per-question scoring loop -> feedback.

    START -> begin_evaluation -> [document subgraph] -> map_answers -> persist_extracted_answers
          -> (loop) evaluate_question -> advance_question -> ...
          -> verify_evaluation -> finalize_evaluation -> [feedback subgraph] -> END

`advance_question` is deliberately a separate node after each score so an interruption
there never re-scores the previous question on resume. Scores are persisted
progressively, making worker retries idempotent per question.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.evaluator import (
    advance_question,
    begin_evaluation,
    evaluate_question,
    finalize_evaluation,
    persist_extracted_answers,
    route_next_question,
    verify_evaluation,
)
from ai_engine.agents.formatter import map_answers
from ai_engine.graphs.document_graph import build_document_graph
from ai_engine.graphs.feedback_graph import build_feedback_graph
from ai_engine.state.assessment_state import AssessmentState

QUESTION_ROUTES = {"evaluate_question": "evaluate_question", "verify_evaluation": "verify_evaluation"}


def build_evaluation_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    document = build_document_graph()
    feedback = build_feedback_graph()
    builder.add_node("begin_evaluation", begin_evaluation)
    builder.add_node("extract_submission", document)
    builder.add_node("map_answers", map_answers)
    builder.add_node("persist_extracted_answers", persist_extracted_answers)
    builder.add_node("evaluate_question", evaluate_question)
    builder.add_node("advance_question", advance_question)
    builder.add_node("verify_evaluation", verify_evaluation)
    builder.add_node("finalize_evaluation", finalize_evaluation)
    builder.add_node("feedback", feedback)

    builder.add_edge(START, "begin_evaluation")
    builder.add_edge("begin_evaluation", "extract_submission")
    builder.add_edge("extract_submission", "map_answers")
    builder.add_edge("map_answers", "persist_extracted_answers")
    builder.add_conditional_edges("persist_extracted_answers", route_next_question, QUESTION_ROUTES)
    builder.add_edge("evaluate_question", "advance_question")
    builder.add_conditional_edges("advance_question", route_next_question, QUESTION_ROUTES)
    builder.add_edge("verify_evaluation", "finalize_evaluation")
    builder.add_edge("finalize_evaluation", "feedback")
    builder.add_edge("feedback", END)
    return builder.compile(name="evaluation_graph", checkpointer=checkpointer)


graph = build_evaluation_graph()
