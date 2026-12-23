"""Teacher preparation subgraph.

    START
      -> select_question_paper -> [document subgraph] -> record_question_paper
      -> select_answer_key -> (answer key present?) -> [document subgraph] -> record_answer_key
      -> format_questions -> build_knowledge -> generate_rubric
      -> await_rubric_approval  (human-in-the-loop interrupt)
      -> finalize_teacher_prep -> END

The rubric is a proposal only until an authenticated teacher approves it via the API,
which also transitions the exam PREPARING -> READY and resumes this graph.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.formatter import format_questions
from ai_engine.agents.knowledge_base import build_knowledge
from ai_engine.agents.rubric import await_rubric_approval, finalize_teacher_prep, generate_rubric
from ai_engine.agents.teacher_prep import (
    record_answer_key,
    record_question_paper,
    route_answer_key,
    select_answer_key,
    select_question_paper,
)
from ai_engine.graphs.document_graph import build_document_graph
from ai_engine.state.assessment_state import AssessmentState


def build_teacher_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    document = build_document_graph()
    builder.add_node("select_question_paper", select_question_paper)
    builder.add_node("extract_question_paper", document)
    builder.add_node("record_question_paper", record_question_paper)
    builder.add_node("select_answer_key", select_answer_key)
    builder.add_node("extract_answer_key", document)
    builder.add_node("record_answer_key", record_answer_key)
    builder.add_node("format_questions", format_questions)
    builder.add_node("build_knowledge", build_knowledge)
    builder.add_node("generate_rubric", generate_rubric)
    builder.add_node("await_rubric_approval", await_rubric_approval)
    builder.add_node("finalize_teacher_prep", finalize_teacher_prep)

    builder.add_edge(START, "select_question_paper")
    builder.add_edge("select_question_paper", "extract_question_paper")
    builder.add_edge("extract_question_paper", "record_question_paper")
    builder.add_edge("record_question_paper", "select_answer_key")
    builder.add_conditional_edges(
        "select_answer_key",
        route_answer_key,
        {"extract_answer_key": "extract_answer_key", "format_questions": "format_questions"},
    )
    builder.add_edge("extract_answer_key", "record_answer_key")
    builder.add_edge("record_answer_key", "format_questions")
    builder.add_edge("format_questions", "build_knowledge")
    builder.add_edge("build_knowledge", "generate_rubric")
    builder.add_edge("generate_rubric", "await_rubric_approval")
    builder.add_edge("await_rubric_approval", "finalize_teacher_prep")
    builder.add_edge("finalize_teacher_prep", END)
    return builder.compile(name="teacher_graph", checkpointer=checkpointer)


# Module-level export for `langgraph dev` / Studio.
graph = build_teacher_graph()
