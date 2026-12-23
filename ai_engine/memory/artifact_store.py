"""Durable application artifacts (extraction pages, mappings, OCR remote job ids, caches).

Kept separate from LangGraph checkpoints and from Graph state (state only holds
artifact references and small summaries).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.repositories.base import from_mongo


class ArtifactStore:
    def __init__(self, db: Any) -> None:
        self.col = db["agent_artifacts"]
        self.ocr_jobs = db["ocr_remote_jobs"]

    async def save(
        self,
        artifact_id: str,
        *,
        kind: str,
        data: dict[str, Any],
        org_id: str | None = None,
        exam_id: str | None = None,
        workflow_id: str | None = None,
        created_at: datetime | None = None,
    ) -> str:
        doc = {
            "kind": kind,
            "data": data,
            "org_id": org_id,
            "exam_id": exam_id,
            "workflow_id": workflow_id,
            "updated_at": created_at,
        }
        await self.col.update_one(
            {"_id": artifact_id},
            {"$set": doc, "$setOnInsert": {"created_at": created_at}},
            upsert=True,
        )
        return artifact_id

    async def get(self, artifact_id: str) -> dict[str, Any] | None:
        doc = from_mongo(await self.col.find_one({"_id": artifact_id}))
        return doc.get("data") if doc else None

    async def get_doc(self, artifact_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"_id": artifact_id}))

    async def delete_by_exam(self, exam_id: str) -> int:
        res = await self.col.delete_many({"exam_id": exam_id})
        return int(res.deleted_count)

    async def get_ocr_job(self, key: str) -> dict[str, Any] | None:
        return from_mongo(await self.ocr_jobs.find_one({"_id": key}))

    async def save_ocr_job(self, key: str, value: dict[str, Any]) -> None:
        await self.ocr_jobs.update_one({"_id": key}, {"$set": value}, upsert=True)

    async def delete_ocr_jobs_for_exam(self, exam_id: str) -> int:
        res = await self.ocr_jobs.delete_many({"exam_id": exam_id})
        return int(res.deleted_count)


class SimpleCache:
    """Tiny Mongo-backed cache collection used for exam-scoped Tavily results."""

    def __init__(self, db: Any) -> None:
        self.col = db["agent_cache"]

    async def get(self, key: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"_id": key}))

    async def put(self, key: str, value: dict[str, Any]) -> None:
        await self.col.update_one({"_id": key}, {"$set": value}, upsert=True)

    async def delete_for_exam(self, exam_id: str) -> int:
        res = await self.col.delete_many({"value.exam_id": exam_id})
        return int(res.deleted_count)
