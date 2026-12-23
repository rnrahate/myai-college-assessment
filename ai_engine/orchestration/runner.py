"""GraphRunner: checkpoint-aware invocation and resumption of compiled graphs.

Semantics (verified against LangGraph 1.3.x with MongoDBSaver and InMemorySaver):
- Fresh thread: `ainvoke(initial_state, config)` starts at START.
- Existing checkpoint with pending work (`snapshot.next` non-empty: failed mid-run or
  paused at an interrupt): `ainvoke(None, config)` resumes without re-running completed
  nodes.
- Resume after a human interrupt: `ainvoke(Command(resume=payload), config)`.
- Completed thread: returns the existing values unless `restart_if_complete=True`
  (used when a teacher explicitly restarts preparation for the same exam).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command

from ai_engine.deps import GraphDeps, reset_graph_deps, set_graph_deps
from ai_engine.orchestration.routing import WORKFLOW_NAMES
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger
from infrastructure.observability.metrics import METRICS
from infrastructure.observability.tracing import get_observability

logger = get_logger(__name__)


@dataclass
class RunResult:
    values: dict[str, Any]
    interrupted: bool = False
    interrupt: Any = None
    thread_id: str = ""
    workflow: str = ""
    resumed: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        values = self.values or {}
        interrupt = self.interrupt if isinstance(self.interrupt, dict) else {}
        return {
            "workflow": self.workflow,
            "thread_id": self.thread_id,
            "status": values.get("status"),
            "interrupted": self.interrupted,
            "interrupt_kind": interrupt.get("kind"),
            "approval_status": values.get("approval_status"),
            "evaluation_status": values.get("evaluation_status"),
            "evaluation_completed": bool(values.get("evaluation_completed")),
            "feedback_done": bool(values.get("feedback_done")),
            "total_marks": values.get("total_marks"),
            "warnings_count": len(values.get("warnings") or []),
            "completed_actions": (values.get("completed_actions") or [])[-10:],
        }


class GraphRunner:
    def __init__(self, container: Any) -> None:
        self.container = container
        self.graphs: dict[str, Any] = container.graphs

    def graph_for(self, workflow: str) -> Any:
        if workflow not in WORKFLOW_NAMES or workflow not in self.graphs:
            raise ValidationAppError(f"Unknown workflow graph '{workflow}'.", details={"allowed": list(self.graphs.keys())})
        return self.graphs[workflow]

    async def run(
        self,
        workflow: str,
        state: dict[str, Any],
        *,
        thread_id: str,
        deps: GraphDeps,
        resume: Any = None,
        restart_if_complete: bool = False,
        recursion_limit: int = 300,
    ) -> RunResult:
        """Run a workflow with observability (Langfuse/LangSmith span + in-process metrics)."""
        started = time.perf_counter()
        obs = get_observability(self.container)
        meta: dict[str, Any] = {
            "workflow": workflow,
            "thread_id": thread_id,
            "job_id": deps.job_id,
            "exam_id": deps.exam_id,
            "org_id": deps.org_id,
            "resume": resume is not None,
        }
        try:
            if obs is None:
                return await self._run_impl(
                    workflow, state, thread_id=thread_id, deps=deps, resume=resume,
                    restart_if_complete=restart_if_complete, recursion_limit=recursion_limit,
                )
            with obs.span("graph.run", metadata=meta, input={"workflow": workflow, "entry_mode": state.get("entry_mode")}):
                return await self._run_impl(
                    workflow, state, thread_id=thread_id, deps=deps, resume=resume,
                    restart_if_complete=restart_if_complete, recursion_limit=recursion_limit,
                )
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            METRICS.observe("graph_run_ms", duration_ms)
            METRICS.inc("graph_runs")

    async def _run_impl(
        self,
        workflow: str,
        state: dict[str, Any],
        *,
        thread_id: str,
        deps: GraphDeps,
        resume: Any = None,
        restart_if_complete: bool = False,
        recursion_limit: int = 300,
    ) -> RunResult:
        graph = self.graph_for(workflow)
        config: dict[str, Any] = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
        obs = get_observability(self.container)
        if obs is not None:
            handler = obs.langchain_handler()
            if handler is not None:
                config["callbacks"] = [handler]
        token = set_graph_deps(deps)
        resumed = False
        try:
            snapshot = await graph.aget_state(config)
            existing_values = dict(getattr(snapshot, "values", None) or {})
            pending = bool(getattr(snapshot, "next", None)) or bool(getattr(snapshot, "interrupts", None))
            if resume is not None:
                if not existing_values:
                    raise NotFoundError(
                        "No checkpointed workflow exists for this thread.",
                        code="THREAD_NOT_FOUND",
                        details={"workflow": workflow, "thread_id": thread_id},
                    )
                if pending:
                    out = await graph.ainvoke(Command(resume=resume), config)
                    resumed = True
                else:
                    out = existing_values
            elif existing_values and pending:
                out = await graph.ainvoke(None, config)
                resumed = True
            elif existing_values and not restart_if_complete:
                out = existing_values
            else:
                out = await graph.ainvoke(state, config)
            post = await graph.aget_state(config)
        finally:
            reset_graph_deps(token)

        raw = dict(out) if isinstance(out, dict) else {}
        interrupts = raw.pop("__interrupt__", None)
        post_next = bool(getattr(post, "next", None))
        payload: Any = None
        if interrupts:
            first = interrupts[0] if isinstance(interrupts, (list, tuple)) else interrupts
            payload = getattr(first, "value", first)
        elif post_next:
            post_interrupts = getattr(post, "interrupts", None) or ()
            if post_interrupts:
                first = post_interrupts[0] if isinstance(post_interrupts, (list, tuple)) else post_interrupts
                payload = getattr(first, "value", first)
        interrupted = bool(interrupts) or post_next
        values = raw if raw else dict(getattr(post, "values", None) or {})
        return RunResult(
            values=values,
            interrupted=interrupted,
            interrupt=payload,
            thread_id=thread_id,
            workflow=workflow,
            resumed=resumed,
        )

    async def inspect(self, workflow: str, thread_id: str) -> dict[str, Any]:
        graph = self.graph_for(workflow)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        return {
            "workflow": workflow,
            "thread_id": thread_id,
            "values": dict(getattr(snapshot, "values", None) or {}),
            "next": list(getattr(snapshot, "next", None) or []),
            "interrupted": bool(getattr(snapshot, "next", None)),
        }
