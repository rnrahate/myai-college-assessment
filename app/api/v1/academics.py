"""Read-only academic directory endpoints used by teacher UIs to create exams.

Only classes assigned to the authenticated teacher (or all org classes for internal AI service
identities) and subjects of the caller's organization are returned. Students do not get access.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.auth.rbac import Permission, Role
from app.dependencies import get_container, require_roles
from app.services.access import class_ids_for_user

router = APIRouter(prefix="/academics", tags=["academics"])


@router.get("/classes", summary="Classes visible to the authenticated teacher")
async def list_classes(
    user: dict[str, Any] = Depends(require_roles(Role.TEACHER, Role.AI_SERVICE)),
    c: Any = Depends(get_container),
) -> list[dict[str, Any]]:
    org_id = user["org_id"]
    if user.get("role") == Role.AI_SERVICE.value:
        classes = await c.classes.list_for_org(org_id)
    else:
        class_ids = await class_ids_for_user(c, user)
        classes = [k for k in await c.classes.list_for_org(org_id) if k["id"] in set(class_ids)]
    subjects = {s["id"]: s for s in await c.subjects.list_by_org(org_id)}
    return [
        {
            "id": k["id"],
            "name": k["name"],
            "subject_id": k.get("subject_id"),
            "subject_name": (subjects.get(k.get("subject_id") or "") or {}).get("name"),
            "teacher_ids": list(k.get("teacher_ids") or []),
            "student_count": len(await c.enrollments.list_student_ids(k["id"])),
        }
        for k in classes
    ]


@router.get("/subjects", summary="Subjects in the authenticated user's organization")
async def list_subjects(
    user: dict[str, Any] = Depends(require_roles(Role.TEACHER, Role.AI_SERVICE)),
    c: Any = Depends(get_container),
) -> list[dict[str, Any]]:
    subjects = await c.subjects.list_by_org(user["org_id"])
    return [{"id": s["id"], "name": s["name"], "code": s["code"]} for s in subjects]


__all__ = ["Permission", "router"]
