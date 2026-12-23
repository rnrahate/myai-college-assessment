"""Optional LangSmith tracing bridge (fail-open, disabled by default).

Two mechanisms:
1. When enabled, LangGraph runs inherit tracing through standard `LANGCHAIN_*`
   environment variables set in the constructor (auto-instrumentation of LangChain/
   LangGraph components).
2. `span()` / `trace_event()` provide explicit runs for job and workflow stages via
   `langsmith.trace()` (RunTree). Only identifiers, stage names, counts and timings are
   traced - never raw student answers, reference answers or credentials.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator
from typing import Any

from app.core.logging import get_logger
from infrastructure.observability.payload import sanitize

logger = get_logger(__name__)


class LangSmithTracer:
    def __init__(self, settings: Any) -> None:
        self.enabled = bool(settings.langsmith_tracing)
        self.available = False
        if not self.enabled:
            return
        api_key = settings.langsmith_api_key.get_secret_value()
        if not api_key:
            logger.warning("langsmith_enabled_without_api_key")
            return
        try:
            import langsmith  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            logger.warning("langsmith_package_not_installed")
            return
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)
        if not bool(getattr(settings, "trace_io_enabled", False)):
            # Hide node inputs/outputs (state may contain student answers); spans,
            # timings, errors and token counts are still traced.
            os.environ.setdefault("LANGCHAIN_HIDE_INPUTS", "true")
            os.environ.setdefault("LANGCHAIN_HIDE_OUTPUTS", "true")
        self.available = True
        logger.info("langsmith_enabled", project=settings.langsmith_project)

    def _active(self) -> bool:
        return bool(self.enabled and self.available)

    def trace_event(self, name: str, *, metadata: dict[str, Any] | None = None) -> None:
        if not self._active():
            return
        try:
            from langsmith import trace  # type: ignore[import-not-found]

            # `trace` is a context manager (langsmith >= 0.10): __enter__ creates the
            # RunTree, __exit__ patches/flushes it to the API.
            with trace(name, run_type="chain", metadata=sanitize(metadata or {})) as run:
                run.end(outputs={"status": "ok"})
        except Exception as exc:
            logger.debug("langsmith_trace_failed", exc_type=type(exc).__name__)

    @contextlib.contextmanager
    def span(self, name: str, *, metadata: dict[str, Any] | None = None, input: Any = None) -> Iterator[None]:
        """Context manager wrapping a timed LangSmith run. No-op when disabled."""
        if not self._active():
            yield
            return
        try:
            from langsmith import trace  # type: ignore[import-not-found]

            cm = trace(
                name,
                run_type="chain",
                inputs=sanitize(input) if isinstance(input, dict) else None,
                metadata=sanitize(metadata or {}),
            )
        except Exception as exc:
            logger.debug("langsmith_span_start_failed", exc_type=type(exc).__name__)
            yield
            return
        started = time.perf_counter()
        run: Any = None
        entered = False
        try:
            run = cm.__enter__()
            entered = True
        except Exception as exc:
            logger.debug("langsmith_span_start_failed", exc_type=type(exc).__name__)
        try:
            yield
        except BaseException as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            if entered and run is not None:
                with contextlib.suppress(Exception):
                    run.end(outputs={"error": type(exc).__name__, "duration_ms": duration_ms})
                with contextlib.suppress(Exception):
                    cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            if entered and run is not None:
                with contextlib.suppress(Exception):
                    run.end(outputs={"duration_ms": duration_ms})
                with contextlib.suppress(Exception):
                    cm.__exit__(None, None, None)

    def flush(self) -> None:
        if not self._active():
            return
        with contextlib.suppress(Exception):
            from langsmith import Client  # type: ignore[import-not-found]

            Client().flush_batching()
