"""Export every compiled LangGraph workflow as a Mermaid artifact for inspection.

Local only: graph structure is rendered by LangGraph's in-process `get_graph()` and
written to `artifacts/graphs/*.mmd`. Nothing is sent over the network (Studio/external
visualization is opt-in via LangGraph Studio, see docs/DEPLOYMENT.md).

Usage:
    uv run python -m scripts.visualize_graph
"""

from __future__ import annotations

from pathlib import Path

from ai_engine.orchestration.graph_factory import build_graph_set
from scripts._common import banner, run, table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "graphs"


async def main() -> int:
    banner("visualize_graph (local export)")
    graphs = build_graph_set()  # no checkpointer needed for structure inspection
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[list[object]] = []
    for name, graph in sorted(graphs.items()):
        rendered = graph.get_graph().draw_mermaid()
        path = OUTPUT_DIR / f"{name}_graph.mmd"
        path.write_text(rendered + "\n", encoding="utf-8")
        node_count = len(graph.get_graph().nodes)
        rows.append([name, node_count, str(path.relative_to(PROJECT_ROOT))])

    table(["workflow", "nodes", "artifact"], rows)
    print(f"\nexported {len(rows)} graph(s) to {OUTPUT_DIR.relative_to(PROJECT_ROOT)}/")
    print("Render with any Mermaid viewer, or open LangGraph Studio: uv run langgraph up")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
