"""Subjects, classes and enrollments."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo_many


class SubjectRepository(BaseRepo):
    collection_name = "subjects"

    async def create(self, *, org_id: str, name: str, code: str, now: datetime) -> dict[str, Any]:
        return await self.insert(
            {"id": new_id("sub"), "org_id": org_id, "name": name, "code": code.upper(), "created_at": now}
        )

    async def list_by_org(self, org_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"org_id": org_id}).to_list(length=500))


class ClassRepository(BaseRepo):
    collection_name = "classes"

    async def create(
        self, *, org_id: str, subject_id: str, name: str, teacher_ids: list[str], now: datetime
    ) -> dict[str, Any]:
        return await self.insert(
            {
                "id": new_id("cls"),
                "org_id": org_id,
                "subject_id": subject_id,
                "name": name,
                "teacher_ids": list(dict.fromkeys(teacher_ids)),
                "created_at": now,
                "updated_at": now,
            }
        )

    async def list_for_teacher(self, org_id: str, teacher_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"org_id": org_id, "teacher_ids": teacher_id}).to_list(length=500)
        )

    async def list_for_org(self, org_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"org_id": org_id}).to_list(length=500))

    async def add_teacher(self, class_id: str, teacher_id: str, now: datetime) -> None:
        await self.col.update_one(
            {"_id": class_id}, {"$addToSet": {"teacher_ids": teacher_id}, "$set": {"updated_at": now}}
        )


class EnrollmentRepository(BaseRepo):
    collection_name = "enrollments"

    async def enroll(self, *, org_id: str, class_id: str, student_id: str, now: datetime) -> dict[str, Any]:
        existing = await self.col.find_one({"class_id": class_id, "student_id": student_id})
        if existing:
            return {"id": str(existing["_id"]), "org_id": org_id, "class_id": class_id, "student_id": student_id}
        return await self.insert(
            {
                "id": new_id("enr"),
                "org_id": org_id,
                "class_id": class_id,
                "student_id": student_id,
                "created_at": now,
            }
        )

    async def is_enrolled(self, class_id: str, student_id: str) -> bool:
        return await self.col.find_one({"class_id": class_id, "student_id": student_id}) is not None

    async def list_student_ids(self, class_id: str) -> list[str]:
        cursor = self.col.find({"class_id": class_id}, {"student_id": 1}).sort("student_id", 1)
        return [d["student_id"] async for d in cursor]

    async def list_class_ids_for_student(self, student_id: str) -> list[str]:
        cursor = self.col.find({"student_id": student_id}, {"class_id": 1})
        return [d["class_id"] async for d in cursor]


class CounterRepository:
    """Atomic sequence counters (progress events, versions)."""

    def __init__(self, db) -> None:
        self.col = db["counters"]

    async def next(self, key: str) -> int:
        doc = await self.col.find_one_and_update(
            {"_id": key},
            {"$inc": {"value": 1}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        return int(doc["value"])
