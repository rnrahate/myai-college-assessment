"""Session helpers: refresh session lifecycle is persisted in MongoDB (sessions repo)."""

from __future__ import annotations

from datetime import datetime

from app.core.exceptions import AuthenticationError


def ensure_session_active(session: dict | None, user_id: str, now: datetime) -> dict:
    if session is None:
        raise AuthenticationError("Session not found.")
    if session.get("user_id") != user_id:
        raise AuthenticationError("Session does not match token subject.")
    if session.get("revoked_at") is not None:
        raise AuthenticationError("Session has been revoked.")
    expires_at: datetime = session["expires_at"]
    if expires_at <= now:
        raise AuthenticationError("Session has expired.")
    return session
