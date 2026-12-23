"""Taskiq scheduler entrypoint (`uv run taskiq scheduler scheduler.scheduler:scheduler`).

Exactly one scheduler process should run per environment. It only enqueues `myai.reconcile_system`
on a fixed interval into the Redis Stream; reconciliation logic runs inside a worker process via
MongoDB. If the scheduler is temporarily down, no durable state is lost: jobs remain PENDING/RETRY
in MongoDB and deadlines are caught up on the next tick after restart.
"""

from __future__ import annotations

from taskiq.schedule_sources import LabelScheduleSource
from taskiq.scheduler.scheduler import TaskiqScheduler

from workers.broker import broker
from workers.tasks import RECONCILE_INTERVAL_SECONDS, RECONCILE_SCHEDULE_ID

schedule_source = LabelScheduleSource(broker)
scheduler = TaskiqScheduler(broker, sources=[schedule_source])

__all__ = ["RECONCILE_INTERVAL_SECONDS", "RECONCILE_SCHEDULE_ID", "schedule_source", "scheduler"]
