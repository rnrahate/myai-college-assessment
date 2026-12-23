"""Job dispatchers.

`InlineDispatcher` runs a job to completion inside the caller's task (tests, offline
demo, single-process development). `TaskiqDispatcher` pushes the job id onto a Redis
Stream via Taskiq; the durable job document in MongoDB remains the source of truth, so a
lost Redis message is recovered by scheduler reconciliation.
"""

from __future__ import annotations

import inspect
from typing import Any, Protocol

from app.core.logging import get_logger

logger = get_logger(__name__)


class Dispatcher(Protocol):
    name: str

    async def dispatch(self, job_id: str) -> dict[str, Any]: ...


class InlineDispatcher:
    name = "inline"

    def __init__(self, container: Any, worker_id: str = "inline-worker") -> None:
        self.container = container
        self.worker_id = worker_id

    async def dispatch(self, job_id: str) -> dict[str, Any]:
        from ai_engine.jobs.handlers import execute_job

        result = await execute_job(self.container, job_id, worker_id=self.worker_id)
        return {"dispatched": True, "mode": "inline", "job_id": job_id, "result": result}


class TaskiqDispatcher:
    name = "taskiq"

    def __init__(self, container: Any) -> None:
        self.container = container

    async def dispatch(self, job_id: str) -> dict[str, Any]:
        try:
            from workers.tasks import execute_job_task

            result = execute_job_task.kiq(job_id=job_id)
            if inspect.isawaitable(result):
                await result
            return {"dispatched": True, "mode": "taskiq", "job_id": job_id}
        except Exception as exc:
            # Dispatch failure is recoverable: the job stays PENDING/RETRY in MongoDB and the
            # scheduler reconciliation loop re-dispatches it.
            logger.error("taskiq_dispatch_failed", job_id=job_id, exc_type=type(exc).__name__)
            return {"dispatched": False, "mode": "taskiq", "job_id": job_id, "error": type(exc).__name__}


def build_dispatcher(container: Any) -> Any:
    mode = container.settings.dispatch_mode
    if container.settings.inline_jobs_synchronously or mode == "inline":
        return InlineDispatcher(container)
    return TaskiqDispatcher(container)
