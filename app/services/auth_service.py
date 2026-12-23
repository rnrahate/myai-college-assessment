"""Authentication service: login, rotating refresh tokens with reuse detection, logout, /users/me."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from app.auth.jwt import create_access_token, create_refresh_token, decode_token
from app.auth.passwords import hash_password, needs_rehash, verify_password
from app.auth.sessions import ensure_session_active
from app.core.exceptions import AuthenticationError, NotFoundError, ValidationAppError
from app.core.ids import new_id, new_token
from app.core.logging import get_logger
from app.schemas.auth import LoginRequest, MeResponse, SessionOut, TokenResponse, UserOut
from app.services.access import class_ids_for_user

logger = get_logger(__name__)

_INVALID_CREDENTIALS = "Invalid email or password."


def _secret(c: Any) -> str:
    try:
        return c.settings.require_jwt_secret()
    except RuntimeError as exc:
        raise AuthenticationError("Authentication is not configured on the server.", code="AUTH_NOT_CONFIGURED") from exc


def _user_out(user: dict[str, Any]) -> UserOut:
    return UserOut(
        id=user["id"],
        org_id=user["org_id"],
        email=user["email"],
        name=user["name"],
        role=user["role"],
        active=bool(user.get("active", True)),
    )


async def _issue_tokens(c: Any, user: dict[str, Any], session_id: str, now: Any) -> TokenResponse:
    secret = _secret(c)
    s = c.settings
    access = create_access_token(
        user_id=user["id"],
        org_id=user["org_id"],
        role=user["role"],
        session_id=session_id,
        now=now,
        secret=secret,
        algorithm=s.jwt_algorithm,
        expire_minutes=int(s.access_token_expire_minutes),
    )
    refresh = create_refresh_token(
        user_id=user["id"],
        org_id=user["org_id"],
        role=user["role"],
        session_id=session_id,
        now=now,
        secret=secret,
        algorithm=s.jwt_algorithm,
        expire_days=int(s.refresh_token_expire_days),
    )
    return TokenResponse(
        access_token=access.token,
        refresh_token=refresh.token,
        token_type="bearer",
        expires_in=int(s.access_token_expire_minutes) * 60,
        user=_user_out(user),
    )


async def login(c: Any, payload: LoginRequest, *, user_agent: str | None = None, ip: str | None = None) -> TokenResponse:
    """Verify credentials and open a persisted session. Failures are deliberately generic."""
    user = await c.users.get_by_email(payload.email)
    if not user or not user.get("active", True) or not verify_password(payload.password, user.get("password_hash", "")):
        # Constant-ish work whether or not the account exists is not fully possible here without
        # a dummy hash; the generic message and rate limiting still prevent account enumeration.
        raise AuthenticationError(_INVALID_CREDENTIALS, code="INVALID_CREDENTIALS")
    now = c.clock.now()
    if needs_rehash(user.get("password_hash", "")):
        new_hash = hash_password(payload.password)
        await c.users.col.update_one({"_id": user["id"]}, {"$set": {"password_hash": new_hash, "updated_at": now}})
    session_id = new_id("ses")
    refresh_jti = new_token(24)
    expires_at = now + timedelta(days=int(c.settings.refresh_token_expire_days))
    await c.sessions.insert(
        {
            "id": session_id,
            "user_id": user["id"],
            "org_id": user["org_id"],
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
    tokens = await _issue_tokens(c, user, session_id, now)
    # Re-issue refresh with the persisted jti so refresh rotation checks match.
    secret = _secret(c)
    refresh = create_refresh_token(
        user_id=user["id"],
        org_id=user["org_id"],
        role=user["role"],
        session_id=session_id,
        now=now,
        secret=secret,
        algorithm=c.settings.jwt_algorithm,
        expire_days=int(c.settings.refresh_token_expire_days),
    )
    await c.sessions.col.update_one({"_id": session_id}, {"$set": {"refresh_jti": refresh.jti}})
    tokens.refresh_token = refresh.token
    await c.audit.log(
        action="auth.login",
        org_id=user["org_id"],
        actor_id=user["id"],
        actor_role=user["role"],
        resource_type="session",
        resource_id=session_id,
        timestamp=now,
        metadata={"ip": ip or ""},
    )
    return tokens


async def refresh(c: Any, refresh_token: str) -> TokenResponse:
    """Rotate the refresh token. Presentation of a superseded token revokes the session."""
    secret = _secret(c)
    claims = decode_token(refresh_token, secret=secret, algorithm=c.settings.jwt_algorithm, expected_type="refresh")
    now = c.clock.now()
    session = await c.sessions.get(claims.sid)
    if session is None:
        raise AuthenticationError("Session not found.", code="SESSION_NOT_FOUND")
    if session.get("revoked_at") is not None:
        raise AuthenticationError("Session has been revoked.", code="SESSION_REVOKED")
    if session.get("expires_at") is not None and session["expires_at"] <= now:
        raise AuthenticationError("Session has expired.", code="SESSION_EXPIRED")
    if session.get("user_id") != claims.sub or session.get("refresh_jti") != claims.jti:
        # Reuse of an already-rotated refresh token: revoke the whole session.
        await c.sessions.revoke(claims.sid, now)
        logger.warning("refresh_token_reuse_detected", session_id=claims.sid, user_id=claims.sub)
        await c.audit.log(
            action="auth.refresh_reuse_detected",
            org_id=session.get("org_id"),
            actor_id=claims.sub,
            resource_type="session",
            resource_id=claims.sid,
            timestamp=now,
            metadata={},
        )
        raise AuthenticationError("Refresh token is no longer valid; session revoked.", code="REFRESH_TOKEN_REUSED")
    user = await c.users.get(claims.sub)
    if not user or not user.get("active", True) or user.get("org_id") != session.get("org_id"):
        raise AuthenticationError("Account is not active.", code="ACCOUNT_INACTIVE")
    # Decode the newly minted refresh token to obtain its jti before atomic rotation.
    probe_now = now
    new_refresh = create_refresh_token(
        user_id=user["id"],
        org_id=user["org_id"],
        role=user["role"],
        session_id=claims.sid,
        now=probe_now,
        secret=secret,
        algorithm=c.settings.jwt_algorithm,
        expire_days=int(c.settings.refresh_token_expire_days),
    )
    rotated = await c.sessions.rotate_refresh(claims.sid, claims.jti, new_refresh.jti, now)
    if rotated is None:
        raise AuthenticationError("Refresh token is no longer valid.", code="REFRESH_TOKEN_REUSED")
    access = create_access_token(
        user_id=user["id"],
        org_id=user["org_id"],
        role=user["role"],
        session_id=claims.sid,
        now=now,
        secret=secret,
        algorithm=c.settings.jwt_algorithm,
        expire_minutes=int(c.settings.access_token_expire_minutes),
    )
    return TokenResponse(
        access_token=access.token,
        refresh_token=new_refresh.token,
        token_type="bearer",
        expires_in=int(c.settings.access_token_expire_minutes) * 60,
        user=_user_out(user),
    )


async def logout(c: Any, *, session_id: str, user: dict[str, Any], all_sessions: bool = False) -> int:
    now = c.clock.now()
    revoked = 0
    if all_sessions:
        revoked = await c.sessions.revoke_all_for_user(user["id"], now)
    elif session_id:
        await c.sessions.revoke(session_id, now)
        revoked = 1
    await c.audit.log(
        action="auth.logout_all" if all_sessions else "auth.logout",
        org_id=user.get("org_id"),
        actor_id=user.get("id"),
        actor_role=user.get("role"),
        resource_type="session",
        resource_id=session_id or user.get("id"),
        timestamp=now,
        metadata={"all_sessions": all_sessions, "revoked": revoked},
    )
    return revoked


async def me(c: Any, user: dict[str, Any]) -> MeResponse:
    class_ids = await class_ids_for_user(c, user)
    subject_ids: list[str] = []
    for class_id in class_ids:
        klass = await c.classes.get(class_id)
        if klass and klass.get("subject_id"):
            subject_ids.append(klass["subject_id"])
    return MeResponse(
        id=user["id"],
        org_id=user["org_id"],
        email=user["email"],
        name=user["name"],
        role=user["role"],
        class_ids=class_ids,
        subject_ids=sorted(set(subject_ids)),
    )


async def list_sessions(c: Any, user: dict[str, Any]) -> list[SessionOut]:
    sessions = await c.sessions.list_for_user(user["id"])
    return [
        SessionOut(
            id=s["id"],
            created_at=s["created_at"],
            last_used_at=s.get("last_used_at"),
            expires_at=s["expires_at"],
            revoked_at=s.get("revoked_at"),
        )
        for s in sessions
    ]


async def revoke_session(c: Any, session_id: str, user: dict[str, Any]) -> None:
    session = await c.sessions.get(session_id)
    if not session or session.get("user_id") != user["id"]:
        raise NotFoundError("Session not found.", code="SESSION_NOT_FOUND")
    await c.sessions.revoke(session_id, c.clock.now())


def ensure_not_expired(session: dict[str, Any] | None, user_id: str, now: Any) -> dict[str, Any]:
    """Route-layer convenience wrapper with consistent error typing."""
    try:
        return ensure_session_active(session, user_id, now)
    except AuthenticationError:
        raise


def validate_password_strength(password: str) -> None:
    if not password or len(password) < 8:
        raise ValidationAppError("Password must be at least 8 characters long.")
