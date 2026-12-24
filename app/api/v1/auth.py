"""Authentication and user endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request

from app.dependencies.auth import get_container, get_current_user
from app.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    MeResponse,
    RefreshRequest,
    SessionOut,
    TokenResponse,
    UiSessionIn,
    UiSessionOut,
)
from app.schemas.common import MessageResponse
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])
users_router = APIRouter(prefix="/users", tags=["users"])


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate with email and password",
    description="Verifies Argon2 credentials, opens a persisted session and returns a JWT access token plus a rotating refresh token.",
)
async def login(payload: LoginRequest, request: Request, c: Any = Depends(get_container)) -> TokenResponse:
    ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    return await auth_service.login(c, payload, user_agent=user_agent, ip=ip)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Rotate a refresh token",
    description="Atomically rotates the refresh token. Re-use of a superseded refresh token revokes the whole session.",
)
async def refresh(payload: RefreshRequest, c: Any = Depends(get_container)) -> TokenResponse:
    return await auth_service.refresh(c, payload.refresh_token)


@router.post("/logout", response_model=MessageResponse, summary="Revoke the current session (or all sessions)")
async def logout(
    request: Request,
    payload: LogoutRequest | None = Body(default=None),
    all_sessions: bool = Query(default=False, description="Revoke every active session for this user"),
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> MessageResponse:
    _ = payload  # refresh token body is accepted for client compatibility; revocation is by session id
    revoked = await auth_service.logout(c, session_id=user["session_id"], user=user, all_sessions=all_sessions)
    return MessageResponse(message="Logged out.", detail={"revoked_sessions": revoked})


# ------------------------------------------------------------------ UI sessions (reload persistence)
# The Streamlit console keeps only an opaque sid in its URL; the token bundle
# lives in Redis with a TTL (sliding). Unauthenticated by design: possession of
# the >=32-char random sid is the capability, exactly like a session cookie.
@router.post(
    "/ui-session",
    status_code=201,
    summary="Persist a browser console session (server-side, TTL)",
    description="Stores the token bundle behind an opaque sid so a page reload restores the session. Fail-soft: returns saved=false when Redis is unavailable; login never fails because of this.",
)
async def save_ui_session(payload: UiSessionIn, c: Any = Depends(get_container)) -> MessageResponse:
    saved = await c.ui_sessions.save(payload.sid, payload.model_dump())
    return MessageResponse(message="UI session stored." if saved else "UI session not stored.", detail={"saved": saved})


@router.get(
    "/ui-session/{sid}",
    response_model=UiSessionOut,
    summary="Restore a browser console session by sid",
    description="Returns the stored bundle (sliding its TTL) or 404 when missing/expired. Used on page load; never logged.",
)
async def load_ui_session(sid: str, c: Any = Depends(get_container)) -> UiSessionOut:
    bundle = await c.ui_sessions.load(sid)
    if not bundle:
        from app.core.exceptions import NotFoundError

        raise NotFoundError("UI session not found or expired.", code="UI_SESSION_NOT_FOUND")
    return UiSessionOut.model_validate(bundle)


@router.delete("/ui-session/{sid}", response_model=MessageResponse, summary="Drop a browser console session (logout)")
async def delete_ui_session(sid: str, c: Any = Depends(get_container)) -> MessageResponse:
    await c.ui_sessions.delete(sid)
    return MessageResponse(message="UI session cleared.")


@router.get("/sessions", response_model=list[SessionOut], summary="List your sessions")
async def list_sessions(
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> list[SessionOut]:
    return await auth_service.list_sessions(c, user)


@router.delete("/sessions/{session_id}", response_model=MessageResponse, summary="Revoke one of your sessions")
async def revoke_session(
    session_id: str,
    user: dict[str, Any] = Depends(get_current_user),
    c: Any = Depends(get_container),
) -> MessageResponse:
    await auth_service.revoke_session(c, session_id, user)
    return MessageResponse(message="Session revoked.", detail={"session_id": session_id})


@users_router.get(
    "/me",
    response_model=MeResponse,
    summary="Current authenticated user profile",
    description="Returns the authenticated subject with accessible class and subject identifiers for UI bootstrap.",
)
async def me(user: dict[str, Any] = Depends(get_current_user), c: Any = Depends(get_container)) -> MeResponse:
    return await auth_service.me(c, user)
