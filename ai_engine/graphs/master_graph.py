"""Master assessment graph (supervisor router + seven logical subgraphs).

    START -> supervise --(entry_mode)--> teacher_graph | document_graph | retrieval_graph
                                         | evaluation_graph | feedback_graph | grievance_graph
                                         | retrieval_graph -> END

Design:
- All graphs share one `AssessmentState` (IDs, versions, counters, small summaries only).
- Subgraphs are compiled without their own checkpointer; the production master graph is
  compiled with `MongoDBSaver` (checkpoint database `myai_agent_memory`).
- Module-level `graph` has no checkpointer so `langgraph dev` / Studio can persist with
  its own agent server.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_engine.deps import get_graph_deps
from ai_engine.graphs.document_graph import build_document_graph
from ai_engine.graphs.evaluation_graph import build_evaluation_graph
from ai_engine.graphs.feedback_graph import build_feedback_graph
from ai_engine.graphs.grievance_graph import build_grievance_graph
from ai_engine.graphs.retrieval_graph import build_retrieval_graph
from ai_engine.graphs.teacher_graph import build_teacher_graph
from ai_engine.orchestration.routing import ENTRY_ROUTES, ROUTE_TO_NODE, resolve_entry
from ai_engine.state.assessment_state import AssessmentState
from ai_engine.streaming import events as ev
from app.core.exceptions import ValidationAppError


async def supervise(state: AssessmentState) -> dict[str, Any]:
    """Supervisor entry node: validates the requested entry mode and reports routing."""
    mode = resolve_entry(state.get("entry_mode"))
    deps = get_graph_deps()
    deps.faults.maybe_fail("supervise")
    await deps.emit(
        ev.STAGE_JOB,
        ev.STATUS_STARTED,
        f"Workflow routed to '{mode}'.",
        entry_mode=mode,
    )
    return {
        "entry_mode": mode,
        "status": "running",
        "completed_actions": [*state.get("completed_actions", []), f"supervise:{mode}"],
    }


def route_entry(state: AssessmentState) -> str:
    """Conditional edge from the supervisor: returns the entry MODE.

    The compiled mapping is keyed by entry mode (see `mapping` in
    `build_master_graph`), so the route must return the mode, not the node name.
    """
    mode = resolve_entry(state.get("entry_mode"))
    node = ROUTE_TO_NODE.get(mode)
    if node is None:
        raise ValidationAppError(f"No subgraph registered for entry mode '{mode}'.")
    return mode


def build_master_graph(*, checkpointer: Any | None = None) -> Any:
    builder = StateGraph(AssessmentState)
    builder.add_node("supervise", supervise)
    builder.add_node("teacher_graph", build_teacher_graph())
    builder.add_node("document_graph", build_document_graph())
    builder.add_node("retrieval_graph", build_retrieval_graph())
    builder.add_node("evaluation_graph", build_evaluation_graph())
    builder.add_node("feedback_graph", build_feedback_graph())
    builder.add_node("grievance_graph", build_grievance_graph())
    builder.add_edge(START, "supervise")
    # Mapping: entry mode -> node name (route_entry returns the mode).
    mapping = {mode: node for mode, node in ROUTE_TO_NODE.items() if mode in ENTRY_ROUTES}
    builder.add_conditional_edges("supervise", route_entry, mapping)
    for node in set(mapping.values()):
        builder.add_edge(node, END)
    return builder.compile(name="assessment_master", checkpointer=checkpointer)


# Module-level export for LangGraph Studio (`langgraph.json`).
graph = build_master_graph()
