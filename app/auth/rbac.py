"""Role definitions and permission matrix. Authorization is deterministic Python, never an LLM."""

from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    STUDENT = "student"
    TEACHER = "teacher"
    AI_SERVICE = "ai_service"


class Permission(StrEnum):
    # Teacher-facing
    EXAM_CREATE = "exam:create"
    EXAM_MANAGE = "exam:manage"
    DOCUMENT_UPLOAD = "document:upload"
    RUBRIC_REVIEW = "rubric:review"
    EVALUATION_REVIEW = "evaluation:review"
    RESULT_DECLARE = "result:declare"
    GRIEVANCE_RESOLVE = "grievance:resolve"
    EXAM_ARCHIVE = "exam:archive"
    JOB_RETRY = "job:retry"
    # Student-facing
    EXAM_VIEW_ASSIGNED = "exam:view_assigned"
    SUBMISSION_UPLOAD = "submission:upload"
    RESULT_VIEW_OWN = "result:view_own"
    GRIEVANCE_CREATE = "grievance:create"
    # Shared
    NOTIFICATION_READ = "notification:read"
    JOB_VIEW = "job:view"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.TEACHER: frozenset(
        {
            Permission.EXAM_CREATE,
            Permission.EXAM_MANAGE,
            Permission.DOCUMENT_UPLOAD,
            Permission.RUBRIC_REVIEW,
            Permission.EVALUATION_REVIEW,
            Permission.RESULT_DECLARE,
            Permission.GRIEVANCE_RESOLVE,
            Permission.EXAM_ARCHIVE,
            Permission.JOB_RETRY,
            Permission.NOTIFICATION_READ,
            Permission.JOB_VIEW,
        }
    ),
    Role.STUDENT: frozenset(
        {
            Permission.EXAM_VIEW_ASSIGNED,
            Permission.SUBMISSION_UPLOAD,
            Permission.RESULT_VIEW_OWN,
            Permission.GRIEVANCE_CREATE,
            Permission.NOTIFICATION_READ,
            Permission.JOB_VIEW,
        }
    ),
    Role.AI_SERVICE: frozenset(
        {
            Permission.JOB_VIEW,
            Permission.EVALUATION_REVIEW,
        }
    ),
}


def has_permission(role: str, permission: Permission) -> bool:
    try:
        r = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(r, frozenset())
