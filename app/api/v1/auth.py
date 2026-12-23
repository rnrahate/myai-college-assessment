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
