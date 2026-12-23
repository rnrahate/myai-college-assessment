"""Shared helpers for file uploads and binary document responses."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from fastapi import UploadFile
from starlette.responses import Response

from app.core.exceptions import PayloadTooLargeError, ValidationAppError


async def read_upload(c: Any, file: UploadFile) -> tuple[str, str | None, bytes]:
    """Read an UploadFile enforcing the configured size limit before buffering the whole body."""
    filename = (file.filename or "").strip()
    if not filename:
        raise ValidationAppError("A file name is required.", code="FILENAME_REQUIRED")
    max_bytes = int(c.settings.max_upload_bytes)
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file exceeds the {c.settings.upload_max_mb} MB limit.",
            details={"max_bytes": max_bytes},
        )
    if not data:
        raise ValidationAppError("The uploaded file is empty.", code="EMPTY_FILE")
    return filename, file.content_type, data


def _safe_ascii_filename(filename: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in filename)
    return cleaned[:120] or "document"


def document_response(payload: dict[str, Any]) -> Response:
    """Byte-for-byte original document response with hardened inline preview headers."""
    filename = str(payload.get("filename") or "document")
    disposition = payload.get("disposition") or "attachment"
    quoted = quote(filename, safe="")
    headers = {
        "Content-Disposition": f"{disposition}; filename=\"{_safe_ascii_filename(filename)}\"; filename*=UTF-8''{quoted}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
        "Content-Length": str(len(payload["data"])),
        "X-Document-SHA256": str(payload.get("sha256") or ""),
    }
    return Response(content=payload["data"], media_type=payload.get("media_type") or "application/octet-stream", headers=headers)
