"""Validate `langgraph.json` and every exported graph module.

Checks (offline, no network, no checkpointer):
  1. `langgraph.json` passes LangGraph CLI `validate_config`.
  2. Each configured `path:attr` resolves and is a `CompiledStateGraph`.

Usage:
    uv run python -m scripts.validate_graphs
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from scripts._common import banner, run, table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "langgraph.json"


def _load_module(rel_path: str) -> ModuleType:
    path = (PROJECT_ROOT / rel_path).resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module for {rel_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    banner("validate_graphs (langgraph.json + compiled exports)")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    try:
        from langgraph_cli.config import validate_config

        validate_config(config)
        print(f"config OK: {CONFIG_PATH.name} (python {config.get('python_version')})")
    except ImportError:
        print(
            "langgraph-cli not installed — run `uv sync --locked` (dev group) "
            "or validate graphs only.",
            file=sys.stderr,
        )

    try:
        from langgraph.graph.state import CompiledStateGraph
    except ImportError:
        print("[error] langgraph is not installed", file=sys.stderr)
        return 1

    rows: list[list[Any]] = []
    failures: list[str] = []
    for graph_id, ref in sorted(config.get("graphs", {}).items()):
        rel_path, _, attr = str(ref).partition(":")
        attr = attr or "graph"
        try:
            module = _load_module(rel_path)
            target = getattr(module, attr)
            if not isinstance(target, CompiledStateGraph):
                raise TypeError(f"{rel_path}:{attr} is {type(target).__name__}, not CompiledStateGraph")
            nodes = len(target.get_graph().nodes)
            rows.append([graph_id, rel_path, attr, nodes, "OK"])
        except Exception as exc:  # report every failure, not just the first
            failures.append(graph_id)
            rows.append([graph_id, rel_path, attr, "-", f"FAIL ({type(exc).__name__}: {exc})"])

    table(["graph id", "module", "attr", "nodes", "status"], rows)
    if failures:
        print(f"\nFAILED: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"\nall {len(rows)} graph(s) compiled OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
