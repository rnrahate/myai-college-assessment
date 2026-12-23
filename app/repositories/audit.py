"""Immutable academic audit log and API usage ledger."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo_many


class AuditRepository(BaseRepo):
    collection_name = "audit_logs"

    async def log(
        self,
        *,
        action: str,
        org_id: str | None = None,
        actor_id: str | None = None,
        actor_role: str | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
        exam_id: str | None = None,
        timestamp: datetime,
        metadata: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.insert(
            {
                "id": new_id("aud"),
                "action": action,
                "org_id": org_id,
                "actor_id": actor_id,
                "actor_role": actor_role,
                "resource_type": resource_type,
                "resource_id": resource_id,
                "exam_id": exam_id,
                "timestamp": timestamp,
                "metadata": metadata or {},
                "request_id": request_id,
            }
        )

    async def list_for_resource(self, resource_type: str, resource_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"resource_type": resource_type, "resource_id": resource_id}).sort("timestamp", 1).to_list(length=1000)
        )

    async def list_for_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"exam_id": exam_id}).sort("timestamp", 1).to_list(length=5000)
        )


class UsageRepository(BaseRepo):
    collection_name = "api_usage"

    async def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        entry.setdefault("id", new_id("usg"))
        return await self.insert(entry)

    async def list_for_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).to_list(length=5000))

    async def list_for_job(self, job_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"job_id": job_id}).to_list(length=5000))

    async def estimated_cost(self, *, exam_id: str | None = None, job_id: str | None = None) -> float:
        match: dict[str, Any] = {}
        if exam_id:
            match["exam_id"] = exam_id
        if job_id:
            match["job_id"] = job_id
        pipeline = [{"$match": match}, {"$group": {"_id": None, "total": {"$sum": "$estimated_cost_usd"}}}]
        docs = await self.col.aggregate(pipeline).to_list(length=1)
        return float(docs[0]["total"]) if docs else 0.0

    async def count_job_calls(self, job_id: str) -> int:
        return await self.col.count_documents({"job_id": job_id})
