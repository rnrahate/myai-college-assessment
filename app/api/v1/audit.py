"""Audit trail endpoints (exam owners only; academic audit history is immutable)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.auth.rbac import Permission
from app.core.exceptions import NotFoundError
from app.dependencies import get_container, require_permission
from app.schemas.grading import AuditLogOut
from app.services.access import ensure_teacher_owns_exam

router = APIRouter(tags=["audit"])

AUDIT_VIEW = require_permission(Permission.EXAM_MANAGE)


@router.get(
    "/exams/{exam_id}/audit-logs",
    response_model=list[AuditLogOut],
    summary="Immutable audit trail for an exam (teacher)",
)
async def exam_audit_logs(
    exam_id: str,
    user: dict[str, Any] = Depends(AUDIT_VIEW),
    c: Any = Depends(get_container),
) -> list[AuditLogOut]:
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("org_id") != user.get("org_id"):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    logs = await c.audit.list_for_exam(exam_id)
    return [AuditLogOut.model_validate(d) for d in logs]
