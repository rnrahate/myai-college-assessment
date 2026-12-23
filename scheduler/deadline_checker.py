"""Deadline handling: open/close exams, repair evaluation fan-out, promote review, auto-archive.

Every operation is idempotent and conditional on persisted state, so running this on a fixed
cadence (or twice concurrently) never creates duplicate runs/jobs or double transitions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.services import lifecycle_service

logger = get_logger(__name__)


async def open_and_close_due_exams(c: Any, now: datetime) -> dict[str, list[str]]:
    opened = await lifecycle_service.open_due_exams(c, now)
    closed = await lifecycle_service.close_overdue_exams(c, now)
    return {"opened": opened, "closed": closed}


async def repair_evaluation_fanout(c: Any, now: datetime) -> dict[str, list[str]]:
    """Ensure every frozen valid submission of CLOSED/EVALUATING exams has a run, evaluation and job.

    `start_evaluation` is idempotent per submission (run key + job idempotency key); missing jobs are
    created and dispatched, and REVIEW_PENDING is promoted when all runs are terminal.
    """
    repaired: list[str] = []
    failed: list[str] = []
    for exam in await c.exams.list_by_status([lc.CLOSED, lc.EVALUATING]):
        try:
            await lifecycle_service.start_evaluation(c, exam, now=now)
            repaired.append(exam["id"])
        except Exception as exc:
            failed.append(exam["id"])
            logger.warning("evaluation_fanout_repair_failed", exam_id=exam["id"], exc_type=type(exc).__name__)
    return {"repaired": repaired, "failed": failed}


async def promote_review_pending(c: Any, now: datetime) -> list[str]:
    promoted: list[str] = []
    for exam in await c.exams.list_by_status([lc.EVALUATING]):
        try:
            if await lifecycle_service.maybe_mark_review_pending(c, exam["id"], now):
                promoted.append(exam["id"])
        except Exception as exc:
            logger.warning("review_pending_promotion_failed", exam_id=exam["id"], exc_type=type(exc).__name__)
    return promoted


async def archive_due_exams(c: Any, now: datetime) -> list[str]:
    return await lifecycle_service.auto_archive_due_exams(c, now)


async def process_deadlines(c: Any, now: datetime | None = None) -> dict[str, Any]:
    """One deadline tick across all lifecycle boundaries."""
    now = now or c.clock.now()
    result: dict[str, Any] = {}
    for name, coro_factory in (
        ("open_close", lambda: open_and_close_due_exams(c, now)),
        ("fanout", lambda: repair_evaluation_fanout(c, now)),
        ("review_pending", lambda: promote_review_pending(c, now)),
        ("archive", lambda: archive_due_exams(c, now)),
    ):
        try:
            result[name] = await coro_factory()
        except Exception as exc:  # each stage is independent; never abort the whole tick
            logger.error("deadline_stage_failed", stage=name, exc_type=type(exc).__name__)
            result[name] = {"error": type(exc).__name__}
    return result


__all__ = [
    "archive_due_exams",
    "open_and_close_due_exams",
    "process_deadlines",
    "promote_review_pending",
    "repair_evaluation_fanout",
]
