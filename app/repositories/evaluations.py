"""Extracted answers, evaluation runs, evaluations, results."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many


class ExtractedAnswerRepository(BaseRepo):
    collection_name = "extracted_answers"

    async def upsert(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("ext"))
        existing = await self.col.find_one({"submission_id": doc["submission_id"], "evaluation_run_id": doc["evaluation_run_id"]})
        if existing:
            update = {k: v for k, v in doc.items() if k not in {"id", "_id"}}
            await self.col.update_one({"_id": existing["_id"]}, {"$set": update})
            return {**from_mongo(existing), **update}  # type: ignore[dict-item]
        return await self.insert(doc)

    async def get_by_run(self, evaluation_run_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"evaluation_run_id": evaluation_run_id}))

    async def get_by_submission(self, submission_id: str) -> dict[str, Any] | None:
        return from_mongo(
            await self.col.find_one({"submission_id": submission_id}, sort=[("created_at", -1)])
        )


class EvaluationRunRepository(BaseRepo):
    collection_name = "evaluation_runs"

    async def create_idempotent(self, doc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Returns (run, created). Idempotency key prevents duplicate runs after scheduler retries."""
        doc.setdefault("id", new_id("run"))
        try:
            created = await self.insert(doc)
            return created, True
        except DuplicateKeyError:
            existing = await self.col.find_one({"idempotency_key": doc["idempotency_key"]})
            return from_mongo(existing), False  # type: ignore[return-value]

    async def get_by_submission(self, submission_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"submission_id": submission_id}, sort=[("created_at", -1)]))

    async def get_by_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).sort("created_at", 1).to_list(length=5000))

    async def update_status(self, run_id: str, status: str, now: datetime, **fields: Any) -> dict[str, Any] | None:
        update = {"status": status, "updated_at": now, **fields}
        return from_mongo(await self.col.find_one_and_update({"_id": run_id}, {"$set": update}, return_document=ReturnDocument.AFTER))

    async def mark_deleted(self, run_id: str, now: datetime) -> None:
        await self.col.update_one({"_id": run_id}, {"$set": {"artifacts_deleted": True, "artifacts_deleted_at": now}})


class EvaluationRepository(BaseRepo):
    collection_name = "evaluations"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("evl"))
        doc.setdefault("question_scores", [])
        doc.setdefault("revision", 1)
        doc.setdefault("revisions", [])
        return await self.insert(doc)

    async def get_by_run(self, evaluation_run_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"evaluation_run_id": evaluation_run_id}))

    async def get_by_exam_student(self, exam_id: str, student_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"exam_id": exam_id, "student_id": student_id}))

    async def list_by_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).sort("created_at", 1).to_list(length=5000))

    async def upsert_question_score(self, evaluation_id: str, score: dict[str, Any], now: datetime) -> None:
        """Idempotent per-question save (progressive marks)."""
        q_no = score["q_no"]
        res = await self.col.update_one(
            {"_id": evaluation_id, "question_scores.q_no": q_no},
            {"$set": {"question_scores.$": score, "updated_at": now}},
        )
        if res.matched_count == 0:
            await self.col.update_one(
                {"_id": evaluation_id},
                {"$push": {"question_scores": score}, "$set": {"updated_at": now}},
            )

    async def update_fields(self, evaluation_id: str, fields: dict[str, Any], now: datetime, *, statuses: list[str] | None = None) -> dict[str, Any] | None:
        query: dict[str, Any] = {"_id": evaluation_id}
        if statuses:
            query["status"] = {"$in": statuses}
        update = dict(fields)
        update["updated_at"] = now
        return from_mongo(await self.col.find_one_and_update(query, {"$set": update}, return_document=ReturnDocument.AFTER))

    async def apply_revision(self, evaluation_id: str, revision_entry: dict[str, Any], fields: dict[str, Any], now: datetime) -> dict[str, Any] | None:
        update = dict(fields)
        update["updated_at"] = now
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": evaluation_id},
                {"$set": update, "$inc": {"revision": 1}, "$push": {"revisions": revision_entry}},
                return_document=ReturnDocument.AFTER,
            )
        )


class ResultRepository(BaseRepo):
    collection_name = "results"

    async def upsert(self, exam_id: str, student_id: str, doc: dict[str, Any]) -> dict[str, Any]:
        existing = await self.col.find_one({"exam_id": exam_id, "student_id": student_id})
        if existing:
            update = {k: v for k, v in doc.items() if k not in {"id", "_id"}}
            updated = from_mongo(
                await self.col.find_one_and_update({"_id": existing["_id"]}, {"$set": update}, return_document=ReturnDocument.AFTER)
            )
            return updated  # type: ignore[return-value]
        doc = {**doc, "id": new_id("res"), "exam_id": exam_id, "student_id": student_id}
        return await self.insert(doc)

    async def get_by_exam_student(self, exam_id: str, student_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"exam_id": exam_id, "student_id": student_id}))

    async def list_by_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).to_list(length=5000))

    async def list_for_student(self, org_id: str, student_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"org_id": org_id, "student_id": student_id}).sort("declared_at", -1).to_list(length=500)
        )

    async def mark_deleted(self, exam_id: str, now: datetime) -> int:
        res = await self.col.update_many({"exam_id": exam_id}, {"$set": {"archived": True, "archived_at": now}})
        return int(res.modified_count)
