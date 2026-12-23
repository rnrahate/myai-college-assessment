"""LangGraph checkpointer factory.

Production: MongoDBSaver (langgraph-checkpoint-mongodb) against the dedicated
`myai_agent_memory` database, using a synchronous PyMongo client because the saver's
async methods run sync driver I/O in a worker thread (the event loop is not blocked).

Tests/demo may request the in-memory saver explicitly. langgraph dev / Studio must NOT
use this factory: Agent Server manages its own local persistence.
"""

from __future__ import annotations

from typing import Any


def build_checkpointer(settings: Any, mongo: Any | None, *, backend: str = "mongo") -> tuple[Any, Any | None]:
    """Return (saver, closable_sync_client_or_None)."""
    if backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(), None
    if mongo is None:
        raise ValueError("MongoDB is required for the durable MongoDBSaver checkpointer (or pass backend='memory').")
    from langgraph.checkpoint.mongodb import MongoDBSaver

    sync_client = mongo.sync_client()
    saver = MongoDBSaver(sync_client, db_name=settings.mongodb_checkpoint_database)
    return saver, sync_client
