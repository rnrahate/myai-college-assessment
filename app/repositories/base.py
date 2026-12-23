"""Repository base helpers. All documents use string `_id`; repos expose `id`."""

from __future__ import annotations

from typing import Any

from pymongo.asynchronous.collection import AsyncCollection
from pymongo.asynchronous.database import AsyncDatabase

from app.core.ids import new_id


def from_mongo(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    out = dict(doc)
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out


def from_mongo_many(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [from_mongo(d) for d in docs if d is not None]  # type: ignore[misc]


def to_mongo(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "id" in out:
        out["_id"] = out.pop("id")
    return out


class BaseRepo:
    collection_name: str = ""

    def __init__(self, db: AsyncDatabase[Any]) -> None:
        self.db = db
        self.col: AsyncCollection[Any] = db[self.collection_name]

    async def insert(self, doc: dict[str, Any]) -> dict[str, Any]:
        data = dict(doc)
        if "id" not in data:
            data["id"] = new_id()
        await self.col.insert_one(to_mongo(data))
        return data

    async def get(self, doc_id: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"_id": doc_id}))

    async def delete(self, doc_id: str) -> bool:
        res = await self.col.delete_one({"_id": doc_id})
        return res.deleted_count > 0

    async def count(self, filt: dict[str, Any] | None = None) -> int:
        return await self.col.count_documents(filt or {})

    async def find_many(
        self,
        filt: dict[str, Any] | None = None,
        *,
        sort: list[tuple[str, int]] | None = None,
        limit: int = 500,
        projection: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cursor = self.col.find(filt or {}, projection)
        if sort:
            cursor = cursor.sort(sort)
        if limit:
            cursor = cursor.limit(limit)
        docs = await cursor.to_list(length=limit or None)
        return from_mongo_many(docs)
