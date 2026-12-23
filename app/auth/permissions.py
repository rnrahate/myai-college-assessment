"""Permission dependency helpers (re-exported for clarity)."""

from __future__ import annotations

from app.auth.rbac import Permission, Role, has_permission

__all__ = ["Permission", "Role", "has_permission"]
