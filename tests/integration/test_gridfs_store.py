"""GridFS binary store round-trip (regression for the Session F `_resolve_id` bug).

`GridFSStore.put()` returns a *logical* string id while GridFS stores an auto
`ObjectId` `_id`; before the fix every `get_bytes`/`stat`/`exists`/`delete` lookup
missed and uploads failed with "Document binary is missing from GridFS".
"""

from __future__ import annotations

from typing import Any


async def test_put_returns_logical_string_id(container: Any) -> None:
    store = container.gridfs
    file_id = await store.put(
        "paper.pdf",
        b"%PDF-1.4 synthetic",
        {"exam_id": "exam_1", "kind": "question_paper"},
        content_type="application/pdf",
    )
    assert isinstance(file_id, str)
    # `upload_from_stream(file_id, ...)` stores the logical id as `filename` while the
    # GridFS `_id` is an auto ObjectId: resolution must map one to the other.
    raw = await store.files.find_one({"filename": file_id}, {"_id": 1, "metadata.file_id": 1})
    assert raw is not None
    assert raw["_id"] != file_id  # auto ObjectId, not the logical string id
    assert raw.get("metadata", {}).get("file_id") == file_id


async def test_roundtrip_get_stat_exists_delete(container: Any) -> None:
    store = container.gridfs
    payload = b"%PDF-1.4 " + bytes(range(256)) * 8
    file_id = await store.put("answer-key.pdf", payload, {"kind": "answer_key"}, content_type="application/pdf")

    assert await store.exists(file_id) is True
    assert await store.get_bytes(file_id) == payload

    stat = await store.stat(file_id)
    assert stat is not None
    assert stat["length"] == len(payload)
    # GridFS `filename` carries the logical id; the human filename lives on the
    # `documents` metadata record, content type on the GridFS `metadata` sub-doc.
    assert stat["filename"] == file_id
    assert stat["metadata"]["content_type"] == "application/pdf"
    assert stat["metadata"]["file_id"] == file_id

    assert await store.delete(file_id) is True
    assert await store.exists(file_id) is False
    assert await store.get_bytes(file_id) is None
    assert await store.stat(file_id) is None
    assert await store.delete(file_id) is False


async def test_unknown_id_returns_none_not_raise(container: Any) -> None:
    store = container.gridfs
    assert await store.get_bytes("gfs_does_not_exist") is None
    assert await store.stat("gfs_does_not_exist") is None
    assert await store.exists("gfs_does_not_exist") is False
    assert await store.delete("gfs_does_not_exist") is False


async def test_two_uploads_get_distinct_ids(container: Any) -> None:
    store = container.gridfs
    a = await store.put("a.pdf", b"AAA", {})
    b = await store.put("b.pdf", b"BBB", {})
    assert a != b
    assert await store.get_bytes(a) == b"AAA"
    assert await store.get_bytes(b) == b"BBB"
