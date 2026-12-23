"""FastAPI dependencies: container access, bearer authentication, RBAC and resource scoping.

Authentication is deterministic: JWT access token -> active persisted session -> active user.
Roles come from the user record (never from client-supplied fields). Resource ownership and
organization isolation are enforced inside services using the authenticated subject.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.jwt import decode_token
from app.auth.rbac import Permission, Role, has_permission
from app.auth.sessions import ensure_session_active
from app.core.exceptions import AuthenticationError, PermissionDeniedError
from app.core.logging import bind_context, current_request_id

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token issued by /api/v1/auth/login")


def get_container(request: Request) -> Any:
    container = getattr(request.app.state, "container", None)
    if container is None:
        from app.core.exceptions import ServiceUnavailableError

        raise ServiceUnavailableError(
            "Backend dependencies are not ready. Check /health/ready and the server logs.",
            code="SERVICE_NOT_READY",
        )
    return container


def _secret(container: Any) -> str:
    try:
        return container.settings.require_jwt_secret()
    except RuntimeError as exc:
        raise AuthenticationError("Authentication is not configured on the server.", code="AUTH_NOT_CONFIGURED") from exc


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    container: Any = Depends(get_container),
) -> dict[str, Any]:
    """Resolve and validate the authenticated subject from an access token."""
    if credentials is None or not credentials.credentials or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Missing or malformed Authorization bearer token.", code="MISSING_TOKEN")
    claims = decode_token(
        credentials.credentials,
        secret=_secret(container),
        algorithm=container.settings.jwt_algorithm,
        expected_type="access",
    )
    now = container.clock.now()
    session = await container.sessions.get(claims.sid)
    ensure_session_active(session, claims.sub, now)
    user = await container.users.get(claims.sub)
    if not user or not user.get("active", True) or user.get("org_id") != claims.org_id:
        raise AuthenticationError("Account is not active or no longer matches the session.", code="ACCOUNT_INACTIVE")
    principal = {**user, "session_id": claims.sid}
    bind_context(user_id=user["id"], org_id=user["org_id"], role=user.get("role"), request_id=current_request_id())
    request.state.user_id = user["id"]
    request.state.session_id = claims.sid
    return principal


def require_permission(permission: Permission) -> Callable[..., Any]:
    async def _dependency(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if not has_permission(str(user.get("role") or ""), permission):
            raise PermissionDeniedError(
                "Your role does not grant permission for this action.",
                code="PERMISSION_DENIED",
                details={"required_permission": permission.value},
            )
        return user

    return _dependency


def require_roles(*roles: Role) -> Callable[..., Any]:
    allowed = {r.value for r in roles}

    async def _dependency(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user.get("role") not in allowed:
            raise PermissionDeniedError(
                "Your role does not grant access to this resource.",
                code="ROLE_NOT_ALLOWED",
            )
        return user

    return _dependency
