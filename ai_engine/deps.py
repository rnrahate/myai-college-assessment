"""Graph runtime dependencies injected through a context variable.

Nodes never receive services through graph state (which is checkpointed and must
stay serialisable). The GraphRunner sets the active deps for the duration of an
invoke/resume; the Agent Server (`langgraph dev`) falls back to an isolated dev
runtime when no deps are set.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from ai_engine.streaming.events import build_event
from app.core.exceptions import ProviderTransientError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FaultInjector:
    """Demo/test hook: raise one transient interruption at named graph nodes (bounded)."""

    fail_nodes: dict[str, int] = field(default_factory=dict)

    def maybe_fail(self, node: str) -> None:
        remaining = self.fail_nodes.get(node, 0)
        if remaining > 0:
            self.fail_nodes[node] = remaining - 1
            raise ProviderTransientError(
                f"Injected transient interruption at node '{node}' (demo/test fault injection).",
                provider="fault_injector",
                code="INJECTED_INTERRUPTION",
            )


@dataclass
class GraphDeps:
    container: Any
    job_id: str | None = None
    workflow_id: str | None = None
    exam_id: str | None = None
    org_id: str | None = None
    faults: FaultInjector = field(default_factory=FaultInjector)

    # ---- shortcuts ----
    @property
    def settings(self) -> Any:
        return self.container.settings

    @property
    def clock(self) -> Any:
        return self.container.clock

    @property
    def db(self) -> Any:
        return self.container.mongo.db

    @property
    def gateway(self) -> Any:
        return self.container.gateway

    @property
    def artifacts(self) -> Any:
        return self.container.artifacts

    @property
    def ocr(self) -> Any:
        return self.container.ocr

    @property
    def embeddings(self) -> Any:
        return self.container.embeddings

    async def emit(
        self,
        stage: str,
        status: str,
        message: str,
        *,
        completed: int | None = None,
        total: int | None = None,
        retryable: bool | None = None,
        terminal: bool = False,
        **meta: Any,
    ) -> None:
        """Persist a sanitized progress event (best effort; never fails the graph)."""
        if not self.job_id or self.container.events is None:
            return
        job = {
            "id": self.job_id,
            "workflow_id": self.workflow_id or self.job_id,
            "exam_id": self.exam_id,
            "org_id": self.org_id,
        }
        event = build_event(
            job=job,
            stage=stage,
            status=status,
            message=message,
            timestamp=self.clock.now(),
            completed=completed,
            total=total,
            retryable=retryable,
            terminal=terminal,
            meta=meta,
        )
        try:
            await self.container.events.emit(event, job=job)
        except Exception as exc:  # progress must never break academic processing
            logger.warning("graph_progress_emit_failed", exc_type=type(exc).__name__, stage=stage)


_deps_var: ContextVar[GraphDeps | None] = ContextVar("myai_graph_deps", default=None)


def set_graph_deps(deps: GraphDeps) -> Token[GraphDeps | None]:
    return _deps_var.set(deps)


def reset_graph_deps(token: Token[GraphDeps | None]) -> None:
    _deps_var.reset(token)


def get_graph_deps() -> GraphDeps:
    deps = _deps_var.get()
    if deps is not None:
        return deps
    # Agent Server / standalone execution without an injected container.
    from ai_engine.dev_runtime import get_dev_deps

    return get_dev_deps()
