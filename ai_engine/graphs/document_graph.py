"""Document intelligence subgraph.

    START -> prepare_document -> route_ocr_pages --(pending)--> ocr_page -> route_ocr_pages
                                              \\--(none)-----> finalize_document -> END

Pages with usable native text bypass OCR entirely. Only pages lacking usable native text
go through the adaptive 2-tier hosted-OCR gateway:
    PaddleOCR-VL-1.8 (primary) -> MiniCPM-OCR-1.0 (fallback)
Fallback triggers only on error, timeout, quota/429, empty/invalid response, or low quality.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.document_intelligence import (
    finalize_document,
    ocr_page,
    prepare_document,
    route_ocr_pages,
)
from ai_engine.state.assessment_state import AssessmentState

OCR_ROUTES = {"ocr_page": "ocr_page", "finalize_document": "finalize_document"}


def build_document_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    builder.add_node("prepare_document", prepare_document)
    builder.add_node("ocr_page", ocr_page)
    builder.add_node("finalize_document", finalize_document)
    builder.add_edge(START, "prepare_document")
    builder.add_conditional_edges("prepare_document", route_ocr_pages, OCR_ROUTES)
    builder.add_conditional_edges("ocr_page", route_ocr_pages, OCR_ROUTES)
    builder.add_edge("finalize_document", END)
    return builder.compile(name="document_graph", checkpointer=checkpointer)


# Module-level export for `langgraph dev` / LangGraph Studio (no checkpointer: the Agent Server owns persistence).
graph = build_document_graph()
