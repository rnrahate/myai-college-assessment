"""FastAPI dependency providers."""

from app.dependencies.auth import (
    bearer_scheme,
    get_container,
    get_current_user,
    require_permission,
    require_roles,
)

__all__ = [
    "bearer_scheme",
    "get_container",
    "get_current_user",
    "require_permission",
    "require_roles",
]
