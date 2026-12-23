"""Grievance endpoints: student creation/listing, teacher resolution."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.auth.rbac import Permission
from app.dependencies import get_container, get_current_user, require_permission
from app.schemas.grading import (
    GrievanceCreate,
    GrievanceListResponse,
    GrievanceOut,
    GrievanceResolveRequest,
)
from app.services import grievance_service

router = APIRouter(tags=["grievances"])

GRIEVANCE_CREATE = require_permission(Permission.GRIEVANCE_CREATE)
GRIEVANCE_RESOLVE = require_permission(Permission.GRIEVANCE_RESOLVE)


@router.post(
    "/grievances",
    response_model=GrievanceOut,
    status_code=201,
    summary="Raise a question-specific grievance (student)",
    description="Allowed after results are declared and before the grievance deadline. Schedules an independent AI re-score job whose output is only a recommendation for the teacher.",
)
async def create_grievance(
    payload: GrievanceCreate,
    user: dict[str, Any] = Depends(GRIEVANCE_CREATE),
    c: Any = Depends(get_container),
) -> GrievanceOut:
    return await grievance_service.create_grievance(c, payload, user)


@router.get(
    "/student/grievances",
    response_model=GrievanceListResponse,
    summary="List your grievances (student)",
)
async def list_student_grievances(
    user: dict[str, Any] = Depends(GRIEVANCE_CREATE),
    c: Any = Depends(get_container),
) -> GrievanceListResponse:
    return GrievanceListResponse(grievances=await grievance_service.list_student_grievances(c, user))


@router.get(
    "/exams/{exam_id}/grievances",
    response_model=GrievanceListResponse,
    summary="List grievances for an exam (teacher)",
)
async def list_exam_grievances(
    exam_id: str,
    user: dict[str, Any] = Depends(GRIEVANCE_RESOLVE),
    c: Any = Depends(get_container),
) -> GrievanceListResponse:
    return GrievanceListResponse(grievances=await grievance_service.list_exam_grievances(c, exam_id, user))


@router.get(
    "/grievances/{grievance_id}",
    response_model=GrievanceOut,
    summary="Get one grievance (owner student or assigned teacher)",
)
async def get_grievance(
    grievance_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> GrievanceOut:
    return await grievance_service.get_grievance_for_user(c, grievance_id, user)


@router.patch(
    "/grievances/{grievance_id}",
    response_model=GrievanceOut,
    summary="Record a teacher decision on a grievance",
    description="Explicit teacher decision: UPHELD applies revised marks (defaulting to the AI recommendation) as an audited evaluation revision and updates any declared result; REJECTED retains the original marks. Both notify the student and resume the paused grievance graph.",
)
async def resolve_grievance(
    grievance_id: str,
    payload: GrievanceResolveRequest,
    user: dict[str, Any] = Depends(GRIEVANCE_RESOLVE),
    c: Any = Depends(get_container),
) -> GrievanceOut:
    return await grievance_service.resolve_grievance_via_api(c, grievance_id, payload, user)
