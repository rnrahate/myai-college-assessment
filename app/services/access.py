"""Resource-level authorization helpers (tenant + role + ownership).

Routes and services call these helpers so authorization is never role-only:
- Teachers may only access exams they created or that belong to a class they teach.
- Students may only access exams for classes they are enrolled in.
- Every lookup is scoped to the caller's organization.
"""

from __future__ import annotations

from typing import Any

from app.auth.rbac import Role
from app.core.exceptions import NotFoundError, PermissionDeniedError
from app.core.logging import get_logger

logger = get_logger(__name__)


def user_id(user: dict[str, Any]) -> str:
    return str(user.get("id") or user.get("_id") or "")


def user_org(user: dict[str, Any]) -> str:
    return str(user.get("org_id") or "")


def user_role(user: dict[str, Any]) -> str:
    return str(user.get("role") or "")


async def get_exam_for_user(c: Any, exam_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Load an exam scoped to the caller's organization (404 otherwise: no cross-tenant leak)."""
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("org_id") != user_org(user):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    return exam


async def teacher_owns_exam(c: Any, exam: dict[str, Any], user: dict[str, Any]) -> bool:
    if user_role(user) == Role.AI_SERVICE.value:
        return exam.get("org_id") == user_org(user)
    if user_role(user) != Role.TEACHER.value:
        return False
    if exam.get("org_id") != user_org(user):
        return False
    if exam.get("created_by") == user_id(user):
        return True
    klass = await c.classes.get(exam.get("class_id") or "")
    return bool(klass and user_id(user) in (klass.get("teacher_ids") or []))


async def ensure_teacher_owns_exam(c: Any, exam: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    if user_role(user) not in {Role.TEACHER.value, Role.AI_SERVICE.value}:
        raise PermissionDeniedError("Teacher access is required for this action.")
    if exam.get("org_id") != user_org(user):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    if not await teacher_owns_exam(c, exam, user):
        raise PermissionDeniedError("You are not assigned to this exam.", code="EXAM_NOT_ASSIGNED")
    return exam


async def ensure_teacher_owns_class(c: Any, klass: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    if user_role(user) not in {Role.TEACHER.value, Role.AI_SERVICE.value}:
        raise PermissionDeniedError("Teacher access is required for this action.")
    if klass.get("org_id") != user_org(user):
        raise NotFoundError("Class not found.", code="CLASS_NOT_FOUND")
    if user_role(user) == Role.TEACHER.value and user_id(user) not in (klass.get("teacher_ids") or []):
        raise PermissionDeniedError("You are not assigned to this class.", code="CLASS_NOT_ASSIGNED")
    return klass


async def ensure_student_enrolled(c: Any, exam: dict[str, Any], user: dict[str, Any]) -> None:
    if user_role(user) != Role.STUDENT.value:
        raise PermissionDeniedError("Student access is required for this action.")
    if exam.get("org_id") != user_org(user):
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    if not await c.enrollments.is_enrolled(exam.get("class_id") or "", user_id(user)):
        raise PermissionDeniedError("You are not enrolled in the class for this exam.", code="EXAM_NOT_ASSIGNED")


async def class_ids_for_user(c: Any, user: dict[str, Any]) -> list[str]:
    if user_role(user) == Role.STUDENT.value:
        return await c.enrollments.list_class_ids_for_student(user_id(user))
    if user_role(user) == Role.TEACHER.value:
        klasses = await c.classes.list_for_teacher(user_org(user), user_id(user))
        return [k["id"] for k in klasses]
    klasses = await c.classes.list_for_org(user_org(user))
    return [k["id"] for k in klasses]
