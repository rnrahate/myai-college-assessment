"""Exam, question, rubric and knowledge-chunk repositories."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many


class ExamRepository(BaseRepo):
    collection_name = "exams"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        return await self.insert(doc)

    async def transition(
        self,
        exam_id: str,
        *,
        allowed_from: list[str],
        to_status: str,
        now: datetime,
        fields: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Atomic conditional status transition (prevents concurrent close/reopen races)."""
        update: dict[str, Any] = {"status": to_status, "updated_at": now}
        if fields:
            update.update(fields)
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": exam_id, "status": {"$in": allowed_from}},
                {"$set": update},
                return_document=ReturnDocument.AFTER,
            )
        )

    async def update_fields(
        self,
        exam_id: str,
        fields: dict[str, Any],
        now: datetime,
        *,
        allowed_statuses: list[str] | None = None,
    ) -> dict[str, Any] | None:
        query: dict[str, Any] = {"_id": exam_id}
        if allowed_statuses is not None:
            query["status"] = {"$in": allowed_statuses}
        update = dict(fields)
        update["updated_at"] = now
        return from_mongo(await self.col.find_one_and_update(query, {"$set": update}, return_document=ReturnDocument.AFTER))

    async def list_for_teacher(self, org_id: str, teacher_id: str, class_ids: list[str]) -> list[dict[str, Any]]:
        query = {
            "org_id": org_id,
            "$or": [{"created_by": teacher_id}, {"class_id": {"$in": class_ids}}],
        }
        return from_mongo_many(await self.col.find(query).sort("created_at", -1).to_list(length=500))

    async def list_for_student(self, org_id: str, class_ids: list[str]) -> list[dict[str, Any]]:
        if not class_ids:
            return []
        return from_mongo_many(
            await self.col.find({"org_id": org_id, "class_id": {"$in": class_ids}})
            .sort("created_at", -1)
            .to_list(length=500)
        )

    async def list_for_org(self, org_id: str, statuses: list[str] | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"org_id": org_id}
        if statuses:
            query["status"] = {"$in": statuses}
        return from_mongo_many(await self.col.find(query).to_list(length=1000))

    async def list_by_status(self, statuses: list[str], *, limit: int = 500) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"status": {"$in": statuses}}).sort("updated_at", 1).limit(limit).to_list(length=limit)
        )

    async def list_due_to_open(self, now: datetime) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find(
                {"status": {"$in": ["READY", "DRAFT", "PREPARING"]}, "opens_at": {"$lte": now}}
            )
            .limit(200)
            .to_list(length=200)
        )

    async def list_overdue(self, now: datetime) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"status": "OPEN", "deadline_at": {"$lte": now}}).limit(500).to_list(length=500)
        )

    async def list_awaiting_archive(self, now: datetime) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find(
                {"status": "GRIEVANCE_PERIOD", "grievance_deadline_at": {"$lte": now}}
            )
            .limit(200)
            .to_list(length=200)
        )


class QuestionRepository(BaseRepo):
    collection_name = "questions"

    async def replace_version(
        self, *, exam_id: str, org_id: str, version: int, items: list[dict[str, Any]], now: datetime
    ) -> list[dict[str, Any]]:
        await self.col.delete_many({"exam_id": exam_id, "version": version})
        docs: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            doc = {
                "id": new_id("q"),
                "org_id": org_id,
                "exam_id": exam_id,
                "version": version,
                "order": idx,
                "created_at": now,
                **item,
            }
            docs.append(doc)
        if docs:
            await self.col.insert_many([{**{k: v for k, v in d.items() if k != "id"}, "_id": d["id"]} for d in docs])
        return docs

    async def list_version(self, exam_id: str, version: int) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"exam_id": exam_id, "version": version}).sort("order", 1).to_list(length=500)
        )

    async def latest_version(self, exam_id: str) -> int:
        doc = await self.col.find({"exam_id": exam_id}).sort("version", -1).limit(1).to_list(length=1)
        return int(doc[0]["version"]) if doc else 0


class RubricRepository(BaseRepo):
    collection_name = "rubrics"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("rub"))
        return await self.insert(doc)

    async def list_for_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).sort("version", -1).to_list(length=50))

    async def get_version(self, exam_id: str, version: int) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"exam_id": exam_id, "version": version}))

    async def next_version(self, exam_id: str) -> int:
        docs = await self.col.find({"exam_id": exam_id}).sort("version", -1).limit(1).to_list(length=1)
        return int(docs[0]["version"]) + 1 if docs else 1

    async def supersede_proposed(self, exam_id: str, now: datetime) -> None:
        await self.col.update_many(
            {"exam_id": exam_id, "status": "PROPOSED"}, {"$set": {"status": "SUPERSEDED", "updated_at": now}}
        )

    async def approve(self, rubric_id: str, approved_by: str, now: datetime) -> dict[str, Any] | None:
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": rubric_id, "status": "PROPOSED"},
                {"$set": {"status": "APPROVED", "approved_by": approved_by, "approved_at": now, "updated_at": now}},
                return_document=ReturnDocument.AFTER,
            )
        )

    async def update_draft(self, rubric_id: str, fields: dict[str, Any], now: datetime) -> dict[str, Any] | None:
        update = dict(fields)
        update["updated_at"] = now
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": rubric_id, "status": "PROPOSED"},
                {"$set": update},
                return_document=ReturnDocument.AFTER,
            )
        )


class KnowledgeRepository(BaseRepo):
    collection_name = "knowledge_chunks"

    async def insert_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        for c in chunks:
            d = dict(c)
            d.setdefault("id", new_id("kch"))
            docs.append(d)
        if docs:
            await self.col.insert_many([{**{k: v for k, v in d.items() if k != "id"}, "_id": d["id"]} for d in docs])
        return docs

    async def list_for_exam(
        self, exam_id: str, *, version: int | None = None, question_no: str | None = None
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"exam_id": exam_id}
        if version is not None:
            query["knowledge_version"] = version
        if question_no is not None:
            query["q_no"] = question_no
        return from_mongo_many(await self.col.find(query).sort("chunk_index", 1).to_list(length=2000))

    async def set_approved(self, exam_id: str, version: int, approved: bool, now: datetime) -> int:
        res = await self.col.update_many(
            {"exam_id": exam_id, "knowledge_version": version},
            {"$set": {"approved": approved, "updated_at": now}},
        )
        return int(res.modified_count)

    async def delete_for_exam(self, exam_id: str) -> int:
        res = await self.col.delete_many({"exam_id": exam_id})
        return int(res.deleted_count)

    async def delete_version(self, exam_id: str, version: int) -> int:
        res = await self.col.delete_many({"exam_id": exam_id, "knowledge_version": version})
        return int(res.deleted_count)
