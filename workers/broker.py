"""Taskiq broker: Redis Streams with bounded retention and a consumer group.

Start commands (separate processes):
    uv run taskiq worker workers.broker:broker
    uv run taskiq scheduler scheduler.scheduler:scheduler

The Redis stream is only a dispatch channel. MongoDB `jobs` is authoritative: the API persists a
job first and then pushes its id; workers claim jobs with conditional leases; the scheduler
re-dispatches due jobs from MongoDB if Redis loses a message or a worker dies.
"""

from __future__ import annotations

from taskiq_redis import RedisStreamBroker

from app.core.config import get_settings

_settings = get_settings()

QUEUE_NAME = "myai:jobs"
CONSUMER_GROUP = "myai-workers"

broker = RedisStreamBroker(
    url=_settings.redis_url,
    queue_name=QUEUE_NAME,
    consumer_group_name=CONSUMER_GROUP,
    maxlen=20000,
    approximate=True,
    xread_block=3000,
    xread_count=10,
)

# Importing the task module registers tasks and their scheduler labels on `broker`.
# This must stay at the bottom: workers.tasks imports `broker` from this module.
from workers import tasks as _tasks  # noqa: E402, F401

__all__ = ["CONSUMER_GROUP", "QUEUE_NAME", "broker"]
