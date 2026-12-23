"""Submission repository with atomic pointer replacement and freezing."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many


class SubmissionRepository(BaseRepo):
    collection_name = "submissions"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("subm"))
        return await self.insert(doc)

    async def get_by_exam_student(self, exam_id: str, student_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"exam_id": exam_id, "student_id": student_id}))

    async def list_by_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).to_list(length=5000))

    async def replace_current_file(
        self,
        submission_id: str,
        *,
        document_id: str,
        file_id: str,
        version: int,
        now: datetime,
        history_entry: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Atomically swap the current valid document pointer (only while ACTIVE)."""
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": submission_id, "status": "ACTIVE"},
                {
                    "$set": {
                        "current_document_id": document_id,
                        "current_file_id": file_id,
                        "version": version,
                        "updated_at": now,
                        "uploaded_at": now,
                    },
                    "$push": {"history": history_entry},
                },
                return_document=ReturnDocument.AFTER,
            )
        )

    async def freeze(self, submission_id: str, now: datetime, *, frozen_version: int | None = None) -> dict[str, Any] | None:
        """Atomically freeze an ACTIVE submission.

        When `frozen_version` is omitted the version is captured from the document
        itself inside the update pipeline. This closes the race where a student
        swaps in a newer valid upload between the closer's read and the freeze:
        either the swap committed first (and its version is frozen) or the freeze
        committed first (and the late swap is rejected because status != ACTIVE).
        """
        version_expr: Any = {"$ifNull": ["$version", 0]} if frozen_version is None else int(frozen_version)
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": submission_id, "status": "ACTIVE"},
                [
                    {
                        "$set": {
                            "status": "FROZEN",
                            "frozen_at": now,
                            "frozen_version": version_expr,
                            "updated_at": now,
                        }
                    }
                ],
                return_document=ReturnDocument.AFTER,
            )
        )
