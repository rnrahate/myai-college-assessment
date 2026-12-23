"""`myai-college` console entry point (see pyproject [project.scripts]).

Delegates to the individual script modules so both invocations work:
    uv run myai-college <command>
    uv run python -m scripts.<module>
"""

from __future__ import annotations

import argparse
import sys

_COMMANDS = {
    "init-database": ("scripts.init_database", "Initialise MongoDB collections and indexes."),
    "create-vector-index": ("scripts.create_vector_index", "Validate/document/create the Atlas Vector Search index."),
    "verify-credentials": ("scripts.verify_credentials", "Report credential presence/masking (no secrets shown)."),
    "list-models": ("scripts.list_available_models", "List registry models, routing policies and budgets."),
    "verify-providers": ("scripts.verify_providers", "Show provider gates; --live for read-only probes."),
    "seed-demo-data": ("scripts.seed_demo_data", "Seed synthetic demo org/teacher/students/class."),
    "visualize-graph": ("scripts.visualize_graph", "Export compiled graphs as Mermaid artifacts."),
    "run-demo": ("scripts.run_agentic_demo", "Run the offline end-to-end agentic demo."),
    "benchmark-ocr": ("scripts.benchmark_ocr_providers", "OCR provider benchmark (dry-run by default)."),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="myai-college", description="MyAI College V1 operational commands.")
    parser.add_argument("command", choices=sorted(_COMMANDS), help="command to run")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed to the command")
    ns = parser.parse_args(argv)

    module_name, _help = _COMMANDS[ns.command]
    import importlib

    module = importlib.import_module(module_name)
    entry = getattr(module, "main", None)
    if entry is None:
        print(f"[error] {module_name} has no main()", file=sys.stderr)
        return 1
    # Forward remaining argv so sub-commands keep their own flags (e.g. --live, --apply).
    remaining = list(ns.args)
    try:
        result = entry(remaining) if _accepts_argv(entry) else entry()
        if hasattr(result, "__await__"):
            import asyncio

            result = asyncio.run(result)
        return int(result or 0)
    except SystemExit as exc:  # sub-parsers call sys.exit themselves
        return int(exc.code or 0)
    except KeyboardInterrupt:  # pragma: no cover
        print("Interrupted.")
        return 130
    except Exception as exc:  # pragma: no cover - top-level guard
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _accepts_argv(entry) -> bool:
    import inspect

    try:
        sig = inspect.signature(entry)
    except (TypeError, ValueError):  # pragma: no cover
        return False
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL):
            return True
        if p.name in {"argv", "args"}:
            return True
    return False


if __name__ == "__main__":
    raise SystemExit(main())
