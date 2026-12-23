"""Durable jobs, progress events, notifications and grievances."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many

JOB_PENDING = "PENDING"
JOB_RUNNING = "RUNNING"
JOB_RETRY = "RETRY"
JOB_COMPLETED = "COMPLETED"
JOB_FAILED = "FAILED"
JOB_DEAD_LETTER = "DEAD_LETTER"
JOB_CANCELLED = "CANCELLED"


class JobRepository(BaseRepo):
    collection_name = "jobs"

    async def create_idempotent(self, doc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Create a job once per idempotency_key. Returns (job, created)."""
        doc.setdefault("id", new_id("job"))
        now = doc["created_at"]
        payload = {
            **doc,
            "status": JOB_PENDING,
            "attempts": 0,
            "max_attempts": doc.get("max_attempts", 3),
            "next_attempt_at": now,
            "lease_token": None,
            "lease_expires_at": None,
            "worker_id": None,
            "last_error": None,
            "started_at": None,
            "completed_at": None,
            "result_summary": None,
            "updated_at": now,
        }
        try:
            return await self.insert(payload), True
        except DuplicateKeyError:
            existing = await self.col.find_one({"idempotency_key": payload["idempotency_key"]})
            return from_mongo(existing), False  # type: ignore[return-value]

    async def claim(self, job_id: str, *, worker_id: str, lease_seconds: int, now: datetime) -> dict[str, Any] | None:
        """Conditional claim. Succeeds when PENDING/RETRY and due, or when a stale RUNNING lease expired."""
        lease_until = now + timedelta(seconds=lease_seconds)
        token = new_id("lease")
        return from_mongo(
            await self.col.find_one_and_update(
                {
                    "_id": job_id,
                    "$or": [
                        {"status": {"$in": [JOB_PENDING, JOB_RETRY]}, "next_attempt_at": {"$lte": now}},
                        {"status": JOB_RUNNING, "lease_expires_at": {"$lte": now}},
                    ],
                },
                {
                    "$set": {
                        "status": JOB_RUNNING,
                        "lease_token": token,
                        "lease_expires_at": lease_until,
                        "worker_id": worker_id,
                        "started_at": now,
                        "updated_at": now,
                        "last_heartbeat_at": now,
                    },
                    "$inc": {"attempts": 1},
                },
                return_document=ReturnDocument.AFTER,
            )
        )

    async def heartbeat(self, job_id: str, lease_token: str, *, lease_seconds: int, now: datetime) -> bool:
        res = await self.col.update_one(
            {"_id": job_id, "lease_token": lease_token, "status": JOB_RUNNING},
            {"$set": {"lease_expires_at": now + timedelta(seconds=lease_seconds), "last_heartbeat_at": now}},
        )
        return res.matched_count > 0

    async def complete(self, job_id: str, lease_token: str, *, now: datetime, summary: dict[str, Any] | None = None, status: str = JOB_COMPLETED) -> bool:
        res = await self.col.update_one(
            {"_id": job_id, "lease_token": lease_token, "status": JOB_RUNNING},
            {
                "$set": {
                    "status": status,
                    "completed_at": now,
                    "updated_at": now,
                    "result_summary": summary or {},
                    "lease_expires_at": None,
                }
            },
        )
        return res.modified_count > 0

    async def fail(self, job_id: str, lease_token: str, *, error: dict[str, Any], retryable: bool, now: datetime, base_delay_seconds: int) -> dict[str, Any] | None:
        job = await self.get(job_id)
        if not job or job.get("lease_token") != lease_token:
            return None
        attempts = int(job.get("attempts", 0))
        max_attempts = int(job.get("max_attempts", 3))
        if retryable and attempts < max_attempts:
            delay = base_delay_seconds * (2 ** max(0, attempts - 1))
            return from_mongo(
                await self.col.find_one_and_update(
                    {"_id": job_id, "lease_token": lease_token, "status": JOB_RUNNING},
                    {
                        "$set": {
                            "status": JOB_RETRY,
                            "last_error": error,
                            "next_attempt_at": now + timedelta(seconds=delay),
                            "lease_token": None,
                            "lease_expires_at": None,
                            "updated_at": now,
                        }
                    },
                    return_document=ReturnDocument.AFTER,
                )
            )
        new_status = JOB_DEAD_LETTER if retryable else JOB_FAILED
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": job_id, "lease_token": lease_token, "status": JOB_RUNNING},
                {
                    "$set": {
                        "status": new_status,
                        "last_error": error,
                        "lease_token": None,
                        "lease_expires_at": None,
                        "completed_at": now,
                        "updated_at": now,
                    }
                },
                return_document=ReturnDocument.AFTER,
            )
        )

    async def release(self, job_id: str, lease_token: str, *, now: datetime) -> bool:
        """Graceful shutdown: return the job to the queue without consuming an attempt."""
        res = await self.col.update_one(
            {"_id": job_id, "lease_token": lease_token, "status": JOB_RUNNING},
            {"$set": {"status": JOB_RETRY, "next_attempt_at": now, "lease_token": None, "lease_expires_at": None, "updated_at": now}, "$inc": {"attempts": -1}},
        )
        return res.modified_count > 0

    async def requeue_stale(self, now: datetime) -> list[dict[str, Any]]:
        """Move RUNNING jobs with expired leases back to RETRY (stale-worker fencing)."""
        cursor = self.col.find({"status": JOB_RUNNING, "lease_expires_at": {"$lte": now}})
        stale = await cursor.to_list(length=500)
        requeued: list[dict[str, Any]] = []
        for job in stale:
            updated = from_mongo(
                await self.col.find_one_and_update(
                    {"_id": job["_id"], "status": JOB_RUNNING, "lease_token": job.get("lease_token")},
                    {
                        "$set": {
                            "status": JOB_RETRY,
                            "lease_token": None,
                            "lease_expires_at": None,
                            "next_attempt_at": now,
                            "last_error": {"type": "StaleLease", "message": "Worker lease expired; requeued", "retryable": True},
                            "updated_at": now,
                        }
                    },
                    return_document=ReturnDocument.AFTER,
                )
            )
            if updated:
                requeued.append(updated)
        return requeued

    async def list_due(self, now: datetime, limit: int = 200) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"status": {"$in": [JOB_PENDING, JOB_RETRY]}, "next_attempt_at": {"$lte": now}})
            .sort("next_attempt_at", 1)
            .limit(limit)
            .to_list(length=limit)
        )

    async def list_by_exam(self, exam_id: str, *, job_type: str | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"exam_id": exam_id}
        if job_type:
            query["type"] = job_type
        return from_mongo_many(await self.col.find(query).sort("created_at", 1).to_list(length=1000))

    async def list_by_status(self, statuses: list[str], limit: int = 500) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"status": {"$in": statuses}}).limit(limit).to_list(length=limit))

    async def set_status(self, job_id: str, status: str, now: datetime, **fields: Any) -> dict[str, Any] | None:
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": job_id}, {"$set": {**fields, "status": status, "updated_at": now}}, return_document=ReturnDocument.AFTER
            )
        )


class ProgressRepository:
    collection_name = "progress_events"

    def __init__(self, db, counters) -> None:
        self.col = db[self.collection_name]
        self.counters = counters

    async def append(self, event: dict[str, Any]) -> dict[str, Any]:
        job_id = event["job_id"]
        seq = await self.counters.next(f"progress:{job_id}")
        doc = {**event, "seq": seq}
        await self.col.insert_one(doc)
        return doc

    async def list_for_job(self, job_id: str, *, after_seq: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        cursor = self.col.find({"job_id": job_id, "seq": {"$gt": after_seq}}).sort("seq", 1).limit(limit)
        out: list[dict[str, Any]] = []
        async for d in cursor:
            d.pop("_id", None)
            out.append(d)
        return out

    async def latest_seq(self, job_id: str) -> int:
        docs = await self.col.find({"job_id": job_id}).sort("seq", -1).limit(1).to_list(length=1)
        return int(docs[0]["seq"]) if docs else 0


class NotificationRepository(BaseRepo):
    collection_name = "notifications"

    async def create_idempotent(self, doc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        doc.setdefault("id", new_id("ntf"))
        try:
            return await self.insert(doc), True
        except DuplicateKeyError:
            existing = await self.col.find_one({"dedupe_key": doc.get("dedupe_key")})
            return from_mongo(existing), False  # type: ignore[return-value]

    async def list_for_user(self, user_id: str, *, unread_only: bool = False, limit: int = 100) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"user_id": user_id}
        if unread_only:
            query["read"] = False
        return from_mongo_many(await self.col.find(query).sort("created_at", -1).limit(limit).to_list(length=limit))

    async def mark_read(self, notification_id: str, user_id: str, now: datetime) -> bool:
        res = await self.col.update_one({"_id": notification_id, "user_id": user_id}, {"$set": {"read": True, "read_at": now}})
        return res.modified_count > 0

    async def mark_all_read(self, user_id: str, now: datetime) -> int:
        res = await self.col.update_many({"user_id": user_id, "read": False}, {"$set": {"read": True, "read_at": now}})
        return int(res.modified_count)

    async def delete_for_user(self, user_id: str) -> int:
        res = await self.col.delete_many({"user_id": user_id})
        return int(res.deleted_count)


class GrievanceRepository(BaseRepo):
    collection_name = "grievances"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("grv"))
        doc.setdefault("revisions", [])
        return await self.insert(doc)

    async def list_for_student(self, org_id: str, student_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"org_id": org_id, "student_id": student_id}).sort("created_at", -1).to_list(length=200)
        )

    async def list_for_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).sort("created_at", 1).to_list(length=1000))

    async def list_open_for_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"exam_id": exam_id, "status": {"$in": ["OPEN", "UNDER_REVIEW", "REOPENED"]}}).to_list(length=1000)
        )

    async def resolve(self, grievance_id: str, *, fields: dict[str, Any], revision: dict[str, Any], allowed_from: list[str], now: datetime) -> dict[str, Any] | None:
        update = dict(fields)
        update["updated_at"] = now
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": grievance_id, "status": {"$in": allowed_from}},
                {"$set": update, "$push": {"revisions": revision}},
                return_document=ReturnDocument.AFTER,
            )
        )

    async def set_recommendation(self, grievance_id: str, recommendation: dict[str, Any], now: datetime) -> dict[str, Any] | None:
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": grievance_id},
                {"$set": {"ai_recommendation": recommendation, "updated_at": now}},
                return_document=ReturnDocument.AFTER,
            )
        )

    async def mark_under_review(self, grievance_id: str, now: datetime) -> bool:
        res = await self.col.update_one(
            {"_id": grievance_id, "status": "OPEN"},
            {"$set": {"status": "UNDER_REVIEW", "updated_at": now}},
        )
        return res.modified_count > 0

    async def list_for_org(self, org_id: str, *, statuses: list[str] | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"org_id": org_id}
        if statuses:
            query["status"] = {"$in": statuses}
        return from_mongo_many(await self.col.find(query).sort("created_at", -1).to_list(length=1000))
