"""Async MongoDB connection wrapper (PyMongo AsyncMongoClient)."""

from __future__ import annotations

from typing import Any

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Mongo:
    """Owns the async client and exposes the application database.

    One cluster hosts two logical databases: the application database and the
    LangGraph checkpoint database (myai_agent_memory by default).
    """

    def __init__(self, uri: str, database: str, checkpoint_database: str | None = None) -> None:
        if not uri:
            raise ValueError("MONGODB_URI is not configured.")
        self.uri = uri
        self.database_name = database
        self.checkpoint_database_name = checkpoint_database or f"{database}_agent_memory"
        self.client: AsyncMongoClient[Any] = AsyncMongoClient(
            uri,
            tz_aware=True,
            serverSelectionTimeoutMS=8000,
            connectTimeoutMS=8000,
            uuidRepresentation="standard",
        )
        self.db: AsyncDatabase[Any] = self.client[database]
        self.checkpoint_db: AsyncDatabase[Any] = self.client[self.checkpoint_database_name]

    @classmethod
    def from_settings(cls, settings: Settings) -> Mongo:
        return cls(settings.mongodb_uri, settings.mongodb_database, settings.mongodb_checkpoint_database)

    async def ping(self) -> bool:
        await self.client.admin.command("ping")
        return True

    async def close(self) -> None:
        await self.client.close()

    def sync_client(self):
        """Return a *new* synchronous client for libraries that require one (LangGraph MongoDBSaver).

        Caller is responsible for closing it. Async saver methods execute sync
        driver calls in a worker thread, so the event loop is not blocked.
        """
        from pymongo import MongoClient

        return MongoClient(self.uri, tz_aware=True, serverSelectionTimeoutMS=8000)
