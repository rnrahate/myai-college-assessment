"""Routing unit tests: entry modes, supervisor mapping, graph compilation.

Regression coverage for the Session F bug where `route_entry` returned a node name
while the conditional-edge mapping is keyed by entry mode (KeyError on every run).
"""

from __future__ import annotations

import pytest

from ai_engine.graphs.master_graph import build_master_graph, route_entry
from ai_engine.orchestration.routing import (
    ENTRY_ROUTES,
    ROUTE_DESCRIPTIONS,
    ROUTE_TO_NODE,
    SUPERVISOR_MODES,
    resolve_entry,
    thread_id_for,
)
from app.core.exceptions import ValidationAppError


def test_resolve_entry_accepts_registered_modes() -> None:
    for mode in ENTRY_ROUTES:
        assert resolve_entry(mode) == mode


def test_resolve_entry_defaults_to_evaluation() -> None:
    assert resolve_entry(None) == "evaluation"
    assert resolve_entry("") == "evaluation"


def test_resolve_entry_rejects_unknown_mode() -> None:
    with pytest.raises(ValidationAppError):
        resolve_entry("drop_database")


def test_every_entry_route_has_a_target_node() -> None:
    assert set(ENTRY_ROUTES) <= set(ROUTE_TO_NODE)
    assert set(SUPERVISOR_MODES) <= set(ENTRY_ROUTES)


def test_route_entry_returns_the_mode_not_the_node() -> None:
    # Regression: returning the node name broke the compiled mapping (KeyError).
    for mode in ENTRY_ROUTES:
        assert route_entry({"entry_mode": mode}) == mode


def test_master_graph_compiles_and_covers_all_routes() -> None:
    graph = build_master_graph()
    node_names = {getattr(n, "name", n) for n in graph.get_graph().nodes}
    assert "supervise" in node_names
    for mode, node in ROUTE_TO_NODE.items():
        if mode in ENTRY_ROUTES:
            assert node in node_names, f"route target '{node}' missing from compiled graph"


def test_subgraph_builders_all_compile() -> None:
    from ai_engine.orchestration.graph_factory import build_graph_set

    graphs = build_graph_set()
    assert set(graphs) == {"master", "teacher", "document", "retrieval", "evaluation", "feedback", "grievance"}
    for name, g in graphs.items():
        assert len(g.get_graph().nodes) >= 1, f"graph '{name}' has no nodes"


@pytest.mark.parametrize("workflow", ["teacher", "evaluation", "grievance", "feedback", "document", "retrieval"])
def test_thread_id_is_deterministic(workflow: str) -> None:
    state = {"exam_id": "exam_1", "workflow_id": "wf_1", "evaluation_run_id": "run_1", "grievance_id": "g_1"}
    assert thread_id_for(workflow, state) == thread_id_for(workflow, state)


def test_thread_id_unknown_workflow_raises() -> None:
    with pytest.raises(ValidationAppError):
        thread_id_for("nope", {})


def test_route_descriptions_exist_for_supervisor_modes() -> None:
    for mode in SUPERVISOR_MODES:
        assert mode in ROUTE_DESCRIPTIONS
