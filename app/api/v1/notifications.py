"""In-app notification endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.auth.rbac import Permission
from app.dependencies import get_container, require_permission
from app.schemas.common import MessageResponse
from app.schemas.grading import NotificationListResponse, NotificationOut
from app.services import notification_service

router = APIRouter(prefix="/notifications", tags=["notifications"])

NOTIFICATION_READ = require_permission(Permission.NOTIFICATION_READ)


@router.get("", response_model=NotificationListResponse, summary="List your notifications")
async def list_notifications(
    unread_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=200),
    user: dict[str, Any] = Depends(NOTIFICATION_READ),
    c: Any = Depends(get_container),
) -> NotificationListResponse:
    return await notification_service.list_notifications(c, user, unread_only=unread_only, limit=limit)


@router.post("/read-all", response_model=MessageResponse, summary="Mark all your notifications as read")
async def mark_all_read(
    user: dict[str, Any] = Depends(NOTIFICATION_READ),
    c: Any = Depends(get_container),
) -> MessageResponse:
    count = await notification_service.mark_all_read(c, user)
    return MessageResponse(message="Notifications marked as read.", detail={"marked": count})


@router.post("/{notification_id}/read", response_model=NotificationOut, summary="Mark one notification as read")
async def mark_read(
    notification_id: str,
    user: dict[str, Any] = Depends(NOTIFICATION_READ),
    c: Any = Depends(get_container),
) -> NotificationOut:
    return await notification_service.mark_notification_read(c, notification_id, user)
