"""Organization, user and session repositories."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.ids import new_id
from app.repositories.base import BaseRepo, from_mongo, from_mongo_many


class OrganizationRepository(BaseRepo):
    collection_name = "organizations"

    async def create(self, name: str, slug: str, now: datetime) -> dict[str, Any]:
        return await self.insert({"id": new_id("org"), "name": name, "slug": slug, "created_at": now})


class UserRepository(BaseRepo):
    collection_name = "users"

    async def create(
        self,
        *,
        org_id: str,
        email: str,
        name: str,
        role: str,
        password_hash: str,
        now: datetime,
        active: bool = True,
    ) -> dict[str, Any]:
        return await self.insert(
            {
                "id": new_id("usr"),
                "org_id": org_id,
                "email": email.strip().lower(),
                "name": name.strip(),
                "role": role,
                "password_hash": password_hash,
                "active": active,
                "created_at": now,
                "updated_at": now,
            }
        )

    async def get_by_email(self, email: str) -> dict[str, Any] | None:
        return from_mongo(await self.col.find_one({"email": email.strip().lower()}))

    async def list_by_role(self, org_id: str, role: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"org_id": org_id, "role": role}).to_list(length=1000))

    async def set_active(self, user_id: str, active: bool, now: datetime) -> None:
        await self.col.update_one({"_id": user_id}, {"$set": {"active": active, "updated_at": now}})


class SessionRepository(BaseRepo):
    collection_name = "sessions"

    async def create(
        self,
        *,
        user_id: str,
        org_id: str,
        refresh_jti: str,
        expires_at: datetime,
        now: datetime,
        user_agent: str | None = None,
        ip: str | None = None,
    ) -> dict[str, Any]:
        return await self.insert(
            {
                "id": new_id("ses"),
                "user_id": user_id,
                "org_id": org_id,
                "refresh_jti": refresh_jti,
                "expires_at": expires_at,
                "revoked_at": None,
                "created_at": now,
                "last_used_at": now,
                "rotated_at": None,
                "user_agent": (user_agent or "")[:200],
                "ip": ip,
            }
        )

    async def rotate_refresh(self, session_id: str, old_jti: str, new_jti: str, now: datetime) -> dict[str, Any] | None:
        """Atomically swap the refresh jti only if the presented one is current.

        Re-use of an old refresh token fails (rotation + revocation semantics).
        """
        return from_mongo(
            await self.col.find_one_and_update(
                {"_id": session_id, "refresh_jti": old_jti, "revoked_at": None},
                {"$set": {"refresh_jti": new_jti, "rotated_at": now, "last_used_at": now}},
                return_document=ReturnDocument.AFTER,
            )
        )

    async def revoke(self, session_id: str, now: datetime) -> None:
        await self.col.update_one(
            {"_id": session_id, "revoked_at": None},
            {"$set": {"revoked_at": now}},
        )

    async def revoke_all_for_user(self, user_id: str, now: datetime) -> int:
        res = await self.col.update_many(
            {"user_id": user_id, "revoked_at": None}, {"$set": {"revoked_at": now}}
        )
        return int(res.modified_count)

    async def list_for_user(self, user_id: str) -> list[dict[str, Any]]:
        return from_mongo_many(await self.col.find({"user_id": user_id}).to_list(length=200))
