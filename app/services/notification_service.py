"""In-app notifications (creation is handled by lifecycle/result/grievance services)."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import NotFoundError
from app.schemas.grading import NotificationListResponse, NotificationOut
from app.services.access import user_id


async def list_notifications(c: Any, user: dict[str, Any], *, unread_only: bool = False, limit: int = 100) -> NotificationListResponse:
    docs = await c.notifications.list_for_user(user_id(user), unread_only=unread_only, limit=min(max(limit, 1), 200))
    all_unread = await c.notifications.list_for_user(user_id(user), unread_only=True, limit=500)
    return NotificationListResponse(
        notifications=[NotificationOut.model_validate(d) for d in docs],
        unread=len(all_unread),
    )


async def mark_notification_read(c: Any, notification_id: str, user: dict[str, Any]) -> NotificationOut:
    doc = await c.notifications.get(notification_id)
    if not doc or doc.get("user_id") != user_id(user):
        raise NotFoundError("Notification not found.", code="NOTIFICATION_NOT_FOUND")
    now = c.clock.now()
    if not doc.get("read"):
        await c.notifications.mark_read(notification_id, user_id(user), now)
        doc = await c.notifications.get(notification_id) or doc
    return NotificationOut.model_validate(doc)


async def mark_all_read(c: Any, user: dict[str, Any]) -> int:
    return await c.notifications.mark_all_read(user_id(user), c.clock.now())
