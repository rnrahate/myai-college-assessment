"""Durable progress publisher: MongoDB ordered events + best-effort Redis wake-up."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from ai_engine.streaming.event_sanitizer import sanitize_event
from app.core.logging import get_logger

logger = get_logger(__name__)


class ProgressPublisher:
    def __init__(self, progress_repo: Any, *, bus: Any | None = None, clock: Any | None = None) -> None:
        self.repo = progress_repo
        self.bus = bus
        self.clock = clock

    def _now(self) -> datetime:
        return self.clock.now() if self.clock is not None else datetime.now()

    async def emit(self, event: dict[str, Any], *, job: dict[str, Any] | None = None) -> dict[str, Any]:
        """Persist the event (ordered per job) and signal live subscribers.

        `job` is optional; when provided, job status fields fill missing event fields.
        Redis is only a latency optimisation: failure never loses the Mongo-persisted event.
        """
        payload = dict(event)
        if job is not None:
            payload.setdefault("job_id", job["id"])
            payload.setdefault("workflow_id", job.get("workflow_id") or job["id"])
            payload.setdefault("exam_id", job.get("exam_id"))
            payload.setdefault("org_id", job.get("org_id"))
        if not payload.get("timestamp"):
            payload["timestamp"] = self._now().isoformat()
        safe = sanitize_event(payload)
        stored = await self.repo.append(safe)
        if self.bus is not None:
            try:
                await self.bus.publish(f"myai:job:{payload['job_id']}", json.dumps({"seq": stored["seq"], "job_id": payload["job_id"]}))
            except Exception as exc:
                logger.debug("progress_signal_failed", exc_type=type(exc).__name__)
        return stored
