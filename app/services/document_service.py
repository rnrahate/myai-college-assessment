"""Document upload, validation, GridFS storage, previews and draft-exam deletion.

Rules enforced here:
- Every upload is inspected (size, magic bytes, MIME/extension match, PDF/DOCX active
  content, Pillow verify, page quota) BEFORE any metadata pointer changes.
- GridFS objects are immutable. Replacing a question paper / answer key creates a new
  versioned document and switches the exam pointer; the previous document stays as a
  non-current history record until archive retention removes it.
- Exam paper/answer-key uploads are only accepted while the exam is in DRAFT.
- Previews are byte-for-byte original files with role/ownership/tenant checks. Students
  can never preview answer keys or other students' files, and only see the question
  paper while the exam is OPEN and before its deadline.
"""

from __future__ import annotations

from typing import Any

from app.core.exceptions import (
    AppError,
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PermissionDeniedError,
)
from app.core.ids import new_id
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.services.access import (
    ensure_student_enrolled,
    ensure_teacher_owns_exam,
    get_exam_for_user,
    user_id,
)

logger = get_logger(__name__)

_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpeg": "image/jpeg",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
_INLINE_TYPES = {"application/pdf", "image/png", "image/jpeg"}


async def inspect_and_store_file(
    c: Any,
    *,
    org_id: str,
    exam_id: str | None,
    kind: str,
    owner_id: str,
    filename: str,
    content_type: str | None,
    data: bytes,
    version: int = 1,
    is_current: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate raw bytes and persist immutable binary + metadata. Raises typed AppErrors."""
    from ai_engine.guardrails.input_validator import inspect_upload

    info = inspect_upload(
        data,
        filename,
        content_type,
        max_bytes=int(c.settings.max_upload_bytes),
        max_pages=int(c.settings.upload_max_pages),
    )
    now = c.clock.now()
    media_type = _MEDIA_TYPES.get(info.detected_type, "application/octet-stream")
    file_id = new_id("gfs")
    stored_id = await c.gridfs.put(
        info.filename,
        data,
        metadata={
            "file_id": file_id,
            "org_id": org_id,
            "exam_id": exam_id,
            "kind": kind,
            "owner_id": owner_id,
            "version": version,
            "sha256": info.sha256,
        },
        content_type=media_type,
    )
    doc = {
        "id": new_id("doc"),
        "org_id": org_id,
        "exam_id": exam_id,
        "kind": kind,
        "owner_id": owner_id,
        "file_id": stored_id,
        "filename": info.filename,
        "content_type": media_type,
        "size": info.size,
        "sha256": info.sha256,
        "pages": info.pages,
        "detected_type": info.detected_type,
        "status": "VALID",
        "version": version,
        "is_current": is_current,
        "validation_warnings": list(info.warnings),
        "uploaded_at": now,
        "updated_at": now,
        **(extra or {}),
    }
    try:
        return await c.documents.create(doc)
    except Exception:
        # Metadata write failed: remove the just-written binary so no orphan remains.
        try:
            await c.gridfs.delete(stored_id)
        except Exception:  # pragma: no cover - best effort cleanup
            logger.warning("gridfs_cleanup_failed", file_id=stored_id)
        raise


async def _audit_rejection(c: Any, *, action: str, user: dict[str, Any], exam_id: str | None, exc: AppError, filename: str) -> None:
    now = c.clock.now()
    try:
        await c.audit.log(
            action=action,
            org_id=user.get("org_id"),
            actor_id=user.get("id"),
            actor_role=user.get("role"),
            resource_type="document",
            resource_id=exam_id,
            exam_id=exam_id,
            timestamp=now,
            metadata={"code": exc.code, "filename": (filename or "")[:120]},
        )
    except Exception:  # auditing rejection must not mask the original validation error
        logger.warning("upload_rejection_audit_failed", code=exc.code)


async def upload_exam_document(
    c: Any,
    exam_id: str,
    user: dict[str, Any],
    *,
    kind: str,
    filename: str,
    content_type: str | None,
    data: bytes,
) -> dict[str, Any]:
    """Upload / replace the question paper or official answer key while the exam is DRAFT."""
    if kind not in {"question_paper", "answer_key"}:
        raise InvalidStateTransitionError("Unsupported exam document kind.", code="INVALID_DOCUMENT_KIND")
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] != lc.DRAFT:
        raise InvalidStateTransitionError(
            "Question paper and answer key can only be uploaded or replaced while the exam is in DRAFT.",
            code="EXAM_DOCUMENTS_LOCKED",
            details={"status": exam["status"]},
        )
    existing = [d for d in await c.documents.list_by_exam(exam_id, kind=kind) if d.get("status") == "VALID"]
    next_version = max([int(d.get("version") or 0) for d in existing] or [0]) + 1
    try:
        doc = await inspect_and_store_file(
            c,
            org_id=exam["org_id"],
            exam_id=exam_id,
            kind=kind,
            owner_id=user_id(user),
            filename=filename,
            content_type=content_type,
            data=data,
            version=next_version,
            is_current=True,
        )
    except AppError as exc:
        await _audit_rejection(c, action="document.upload_rejected", user=user, exam_id=exam_id, exc=exc, filename=filename)
        raise
    now = c.clock.now()
    # Atomically switch the exam pointer to the new immutable document; old docs stay as history.
    fields: dict[str, Any] = (
        {"question_paper_document_id": doc["id"], "question_paper_file_id": doc["file_id"]}
        if kind == "question_paper"
        else {"answer_key_document_id": doc["id"], "answer_key_file_id": doc["file_id"]}
    )
    fields[f"{kind}_sha256"] = doc["sha256"]
    await c.exams.update_fields(exam_id, fields, now, allowed_statuses=[lc.DRAFT])
    for old in existing:
        if old.get("is_current", True):
            await c.documents.set_current(old["id"], False, now)
    await c.audit.log(
        action="document.uploaded",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="document",
        resource_id=doc["id"],
        exam_id=exam_id,
        timestamp=now,
        metadata={
            "kind": kind,
            "version": doc["version"],
            "size": doc["size"],
            "sha256": doc["sha256"],
            "pages": doc["pages"],
            "filename": doc["filename"],
        },
    )
    return doc


async def _load_doc_by_id(c: Any, document_id: str) -> dict[str, Any]:
    doc = await c.documents.get(document_id)
    if not doc or doc.get("status") == "DELETED":
        raise NotFoundError("Document not found.", code="DOCUMENT_NOT_FOUND")
    return doc


async def _load_doc_by_file(c: Any, file_id: str) -> dict[str, Any]:
    docs = await c.documents.find_many({"file_id": file_id}, limit=1)
    if not docs or docs[0].get("status") == "DELETED":
        raise NotFoundError("Document not found.", code="DOCUMENT_NOT_FOUND")
    return docs[0]


async def build_preview_payload(c: Any, doc: dict[str, Any]) -> dict[str, Any]:
    data = await c.gridfs.get_bytes(doc["file_id"])
    if data is None:
        raise NotFoundError("The document binary is no longer available.", code="DOCUMENT_BINARY_MISSING")
    media_type = doc.get("content_type") or "application/octet-stream"
    return {
        "document_id": doc["id"],
        "file_id": doc["file_id"],
        "filename": doc["filename"],
        "media_type": media_type,
        "data": data,
        "disposition": "inline" if media_type in _INLINE_TYPES else "attachment",
        "size": len(data),
    }


async def preview_document_by_file_id(c: Any, file_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Preview by GridFS file id with strict ownership/role checks."""
    doc = await _load_doc_by_file(c, file_id)
    if doc.get("org_id") != user.get("org_id"):
        raise NotFoundError("Document not found.", code="DOCUMENT_NOT_FOUND")
    exam_id = doc.get("exam_id")
    exam = await c.exams.get(exam_id) if exam_id else None
    role = str(user.get("role") or "")
    if role in {"teacher", "ai_service"}:
        if not exam:
            raise NotFoundError("Exam for this document was not found.", code="EXAM_NOT_FOUND")
        await ensure_teacher_owns_exam(c, exam, user)
    elif role == "student":
        if doc.get("kind") != "submission" or doc.get("owner_id") != user_id(user):
            raise PermissionDeniedError(
                "You may only preview your own submission documents.",
                code="DOCUMENT_ACCESS_DENIED",
            )
    else:
        raise PermissionDeniedError("You are not allowed to preview this document.")
    return await build_preview_payload(c, doc)


async def preview_exam_paper(c: Any, exam_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Question-paper preview: teacher (any time after upload) or student (OPEN and before deadline)."""
    exam = await get_exam_for_user(c, exam_id, user)
    role = str(user.get("role") or "")
    if role in {"teacher", "ai_service"}:
        await ensure_teacher_owns_exam(c, exam, user)
    elif role == "student":
        await ensure_student_enrolled(c, exam, user)
        now = c.clock.now()
        if exam["status"] != lc.OPEN or now >= exam["deadline_at"]:
            raise PermissionDeniedError(
                "The question paper is only available to students while the exam is open and before the deadline.",
                code="PAPER_NOT_VISIBLE",
                details={"status": exam["status"]},
            )
    else:
        raise PermissionDeniedError("You are not allowed to preview this question paper.")
    doc_id = exam.get("question_paper_document_id")
    doc: dict[str, Any] | None = None
    if doc_id:
        doc = await c.documents.get(doc_id)
        if doc and doc.get("status") == "DELETED":
            doc = None
    if doc is None:
        current = [d for d in await c.documents.list_by_exam(exam_id, kind="question_paper") if d.get("status") == "VALID" and d.get("is_current", True)]
        doc = current[-1] if current else None
    if doc is None:
        raise NotFoundError("No question paper has been uploaded for this exam.", code="PAPER_NOT_AVAILABLE")
    return await build_preview_payload(c, doc)


async def delete_draft_exam(c: Any, exam_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Physically delete an unused DRAFT exam and its uploaded binaries. Never allowed after PREPARING."""
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] != lc.DRAFT:
        raise InvalidStateTransitionError(
            "Only exams that are still in DRAFT can be deleted.",
            code="EXAM_NOT_DELETABLE",
            details={"status": exam["status"]},
        )
    if await c.submissions.count({"exam_id": exam_id}) > 0:
        raise ConflictError("Exam has submissions and cannot be deleted.", code="EXAM_HAS_SUBMISSIONS")
    if await c.grievances.list_open_for_exam(exam_id):
        raise ConflictError("Exam has open grievances and cannot be deleted.", code="OPEN_GRIEVANCES")
    now = c.clock.now()
    deleted_files = 0
    for doc in await c.documents.list_by_exam(exam_id):
        if doc.get("file_id") and await c.gridfs.delete(doc["file_id"]):
            deleted_files += 1
        await c.documents.mark_deleted(doc["id"], now)
    deleted_chunks = await c.knowledge.delete_for_exam(exam_id)
    await c.artifacts.col.delete_many({"exam_id": exam_id})
    await c.jobs.col.delete_many({"exam_id": exam_id})
    await c.exams.delete(exam_id)
    await c.audit.log(
        action="exam.deleted",
        org_id=user.get("org_id"),
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="exam",
        resource_id=exam_id,
        exam_id=exam_id,
        timestamp=now,
        metadata={"title": exam.get("title"), "deleted_files": deleted_files, "deleted_chunks": deleted_chunks},
    )
    return {"deleted": True, "exam_id": exam_id, "deleted_files": deleted_files, "deleted_chunks": deleted_chunks}
