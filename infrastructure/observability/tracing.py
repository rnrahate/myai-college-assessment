"""Unified observability facade (structlog + optional Langfuse/LangSmith, fail-open).

Both backends are disabled by default and never break academic workflows. Trace
payloads are sanitised by the individual clients: identifiers, stage names, counts and
timings only - never raw student answers, reference answers, embeddings or credentials.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from app.core.logging import get_logger
from infrastructure.observability.langfuse_client import LangfuseTracer
from infrastructure.observability.langsmith_client import LangSmithTracer
from infrastructure.observability.metrics import METRICS

logger = get_logger(__name__)


class Observability:
    def __init__(self, settings: Any) -> None:
        self.langfuse = LangfuseTracer(settings)
        self.langsmith = LangSmithTracer(settings)

    @property
    def enabled(self) -> bool:
        return bool(self.langfuse.enabled or self.langsmith.enabled)

    @property
    def status(self) -> dict[str, Any]:
        return {
            "langfuse_enabled": self.langfuse.enabled,
            "langfuse_available": self.langfuse.available,
            "langsmith_enabled": self.langsmith.enabled,
            "langsmith_available": self.langsmith.available,
        }

    def trace_event(self, name: str, *, metadata: dict[str, Any] | None = None) -> None:
        """Record a point event on every active backend (never raises)."""
        with contextlib.suppress(Exception):
            self.langfuse.trace_event(name, metadata=metadata)
        with contextlib.suppress(Exception):
            self.langsmith.trace_event(name, metadata=metadata)

    @contextlib.contextmanager
    def span(self, name: str, *, metadata: dict[str, Any] | None = None, input: Any = None) -> Iterator[None]:
        """Timed observation across both backends; re-raises the wrapped error."""
        with self.langfuse.span(name, metadata=metadata, input=input), self.langsmith.span(
            name, metadata=metadata, input=input
        ):
            yield

    def langchain_handler(self) -> Any:
        """Shared LangChain callback handler for per-node traces (None unless TRACE_IO_ENABLED)."""
        with contextlib.suppress(Exception):
            return self.langfuse.langchain_handler()
        return None

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self.langfuse.flush()
        with contextlib.suppress(Exception):
            self.langsmith.flush()


def get_observability(container: Any) -> Observability | None:
    """Safe accessor: containers/mocks without observability return None."""
    obs = getattr(container, "observability", None)
    return obs if isinstance(obs, Observability) else None


__all__ = ["METRICS", "Observability", "get_observability"]
