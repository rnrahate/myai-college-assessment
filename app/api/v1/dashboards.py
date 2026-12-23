"""Role-specific dashboard endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.auth.rbac import Permission, Role
from app.dependencies import get_container, require_permission, require_roles
from app.schemas.grading import StudentDashboardOut, TeacherDashboardOut
from app.services import result_service

router = APIRouter(tags=["dashboards"])


@router.get(
    "/teacher/dashboard",
    response_model=TeacherDashboardOut,
    summary="Teacher dashboard summary",
    description="Exam counts by lifecycle status, pending review/processing exams, recent exams and unread notifications for the authenticated teacher.",
)
async def teacher_dashboard(
    user: dict[str, Any] = Depends(require_roles(Role.TEACHER, Role.AI_SERVICE)),
    c: Any = Depends(get_container),
) -> TeacherDashboardOut:
    return await result_service.teacher_dashboard(c, user)


@router.get(
    "/student/dashboard",
    response_model=StudentDashboardOut,
    summary="Student dashboard summary",
    description="Open exams, upcoming exams, declared results, open grievance count and unread notifications for the authenticated student.",
)
async def student_dashboard(
    user: dict[str, Any] = Depends(require_permission(Permission.EXAM_VIEW_ASSIGNED)),
    c: Any = Depends(get_container),
) -> StudentDashboardOut:
    return await result_service.student_dashboard(c, user)
