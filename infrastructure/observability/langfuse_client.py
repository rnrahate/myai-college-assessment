"""Optional Langfuse tracing client (fail-open, disabled by default).

Trace payloads must never contain raw student answers, reference answers, embeddings or
credentials; callers pass only workflow/job identifiers, stage names, counts and timings.

Uses the Langfuse v5 (OTel-based) client: `start_observation` for spans and
`create_event` for point events. All failures are swallowed - tracing must never break
academic workflows.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from typing import Any

from app.core.logging import get_logger
from infrastructure.observability.payload import sanitize

logger = get_logger(__name__)


class LangfuseTracer:
    def __init__(self, settings: Any) -> None:
        self.enabled = bool(settings.langfuse_enabled)
        self.available = False
        self._client: Any = None
        self._trace_io = bool(getattr(settings, "trace_io_enabled", False))
        self._chain_handler: Any = None
        self._public_key = ""
        if self.enabled:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._public_key = settings.langfuse_public_key.get_secret_value()
                self._client = Langfuse(
                    public_key=self._public_key,
                    secret_key=settings.langfuse_secret_key.get_secret_value(),
                    host=settings.langfuse_base_url,
                )
                self.available = True
                logger.info("langfuse_enabled", host=settings.langfuse_base_url)
            except Exception as exc:
                logger.warning("langfuse_unavailable", exc_type=type(exc).__name__)

    def _active(self) -> bool:
        return bool(self.enabled and self.available and self._client is not None)

    def langchain_handler(self) -> Any:
        """LangChain/LangGraph callback handler for per-node traces.

        Only returned when `TRACE_IO_ENABLED=true`, because the handler records node
        inputs/outputs (state may contain student answers). Returns None otherwise.
        """
        if not (self._active() and self._trace_io):
            return None
        if self._chain_handler is None:
            try:
                from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]

                self._chain_handler = CallbackHandler(public_key=self._public_key or None)
            except Exception as exc:
                logger.warning("langfuse_chain_handler_unavailable", exc_type=type(exc).__name__)
                return None
        return self._chain_handler

    def trace_event(self, name: str, *, metadata: dict[str, Any] | None = None) -> None:
        if not self._active():
            return
        try:
            self._client.create_event(name=name, metadata=sanitize(metadata or {}))
        except Exception as exc:  # tracing must never break academic workflows
            logger.debug("langfuse_trace_failed", exc_type=type(exc).__name__)

    @contextlib.contextmanager
    def span(self, name: str, *, metadata: dict[str, Any] | None = None, input: Any = None) -> Iterator[None]:
        """Context manager wrapping a timed observation (span). No-op when disabled."""
        if not self._active():
            yield
            return
        try:
            observation = self._client.start_observation(
                name=name,
                as_type="chain",
                input=sanitize(input) if input is not None else None,
                metadata=sanitize(metadata or {}),
            )
        except Exception as exc:
            logger.debug("langfuse_span_start_failed", exc_type=type(exc).__name__)
            yield
            return
        started = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            with contextlib.suppress(Exception):
                observation.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                    output={"error": type(exc).__name__, "duration_ms": duration_ms},
                )
            raise
        else:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            with contextlib.suppress(Exception):
                observation.update(output={"duration_ms": duration_ms})

    def flush(self) -> None:
        if self._active():
            with contextlib.suppress(Exception):
                self._client.flush()
