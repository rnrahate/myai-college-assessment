"""Document metadata and GridFS storage repositories."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo.errors import DuplicateKeyError

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many


class DocumentRepository(BaseRepo):
    collection_name = "documents"

    async def create(self, doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("id", new_id("doc"))
        return await self.insert(doc)

    async def list_by_exam(self, exam_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"exam_id": exam_id}
        if kind:
            query["kind"] = kind
        return from_mongo_many(await self.col.find(query).sort("uploaded_at", 1).to_list(length=500))

    async def mark_deleted(self, doc_id: str, now: datetime) -> None:
        await self.col.update_one(
            {"_id": doc_id}, {"$set": {"status": "DELETED", "deleted_at": now}}
        )

    async def set_status(self, doc_id: str, status: str, now: datetime) -> None:
        await self.col.update_one({"_id": doc_id}, {"$set": {"status": status, "updated_at": now}})

    async def list_orphans(self, older_than: datetime) -> list[dict[str, Any]]:
        return from_mongo_many(
            await self.col.find({"kind": "submission", "status": "VALID", "is_current": False, "uploaded_at": {"$lte": older_than}}).to_list(length=1000)
        )

    async def set_current(self, document_id: str, is_current: bool, now: datetime) -> None:
        await self.col.update_one({"_id": document_id}, {"$set": {"is_current": is_current, "updated_at": now}})


class GridFSStore:
    """Immutable binary artifact store backed by MongoDB GridFS.

    Objects are never overwritten. Replacement creates a new GridFS file and the
    owning metadata pointer is swapped atomically. Deletion removes a file only
    when explicitly requested by an authorised retention workflow.
    """

    def __init__(self, db, bucket_name: str = "fs") -> None:
        import gridfs

        self.db = db
        self.bucket_name = bucket_name
        self.bucket = gridfs.AsyncGridFSBucket(db, bucket_name=bucket_name)
        # Also access raw collections for metadata lookups/counts.
        self.files = db[f"{bucket_name}.files"]
        self.chunks = db[f"{bucket_name}.chunks"]

    async def put(self, filename: str, data: bytes, metadata: dict[str, Any], content_type: str = "application/octet-stream") -> str:
        file_id = str(metadata.get("file_id") or new_id("gfs"))
        meta = dict(metadata)
        meta["content_type"] = content_type
        meta.setdefault("file_id", file_id)  # logical id for reverse lookup (GridFS _id is an ObjectId)
        await self.bucket.upload_from_stream(file_id, data, metadata=meta)
        return file_id

    async def _resolve_id(self, file_id: str) -> Any | None:
        """Map the logical string id to the stored GridFS `_id` (ObjectId or string)."""
        if not file_id:
            return None
        doc = await self.files.find_one({"_id": file_id}, {"_id": 1})
        if doc is not None:
            return doc["_id"]
        doc = await self.files.find_one(
            {"$or": [{"filename": file_id}, {"metadata.file_id": file_id}]}, {"_id": 1}
        )
        return doc["_id"] if doc else None

    async def get_bytes(self, file_id: str, max_bytes: int | None = None) -> bytes | None:
        stored_id = await self._resolve_id(file_id)
        if stored_id is None:
            return None
        try:
            stream = await self.bucket.open_download_stream(stored_id)
            data: bytes = await stream.read(max_bytes if max_bytes else -1)
            return data
        except Exception as exc:  # NoResultError or malformed id
            if type(exc).__name__ in {"NoFile", "NoResultError"}:
                return None
            raise

    async def stat(self, file_id: str) -> dict[str, Any] | None:
        stored_id = await self._resolve_id(file_id)
        if stored_id is None:
            return None
        doc = await self.files.find_one({"_id": stored_id})
        if not doc:
            return None
        return {
            "file_id": file_id,
            "length": doc.get("length"),
            "filename": doc.get("filename"),
            "metadata": doc.get("metadata") or {},
            "upload_date": doc.get("uploadDate"),
        }

    async def delete(self, file_id: str) -> bool:
        stored_id = await self._resolve_id(file_id)
        if stored_id is None:
            return False
        try:
            await self.bucket.delete(stored_id)
            return True
        except Exception as exc:
            if type(exc).__name__ in {"NoFile", "NoResultError"}:
                return False
            raise

    async def exists(self, file_id: str) -> bool:
        return await self._resolve_id(file_id) is not None


class AttendanceRepository(BaseRepo):
    collection_name = "attendance"

    async def record(self, *, org_id: str, exam_id: str, student_id: str, status: str, now: datetime) -> dict[str, Any]:
        try:
            return await self.insert(
                {
                    "id": new_id("att"),
                    "org_id": org_id,
                    "exam_id": exam_id,
                    "student_id": student_id,
                    "status": status,
                    "recorded_at": now,
                }
            )
        except DuplicateKeyError:
            existing = await self.col.find_one({"exam_id": exam_id, "student_id": student_id})
            return from_mongo(existing)  # type: ignore[return-value]

    async def list_by_exam(self, exam_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"exam_id": exam_id}).to_list(length=5000))
