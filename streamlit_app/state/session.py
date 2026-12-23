"""JWT session state: token storage, expiry, role bootstrap and one-shot flash messages.

Tokens live only in `st.session_state` (server-side, per browser session) - never in
URLs, never logged, never persisted to disk. The role used for navigation comes from
the backend login/me response; the frontend never asks the user to pick a role.
"""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

AUTH_KEY = "myai_auth"
FLASH_KEY = "myai_flash"

# Refresh slightly before expiry so a request never races the deadline.
EXPIRY_SKEW_SECONDS = 45.0


def auth() -> dict[str, Any] | None:
    """Return the stored auth payload (tokens + user) or None."""
    return st.session_state.get(AUTH_KEY)


def is_authenticated() -> bool:
    return auth() is not None


def set_auth(payload: dict[str, Any]) -> None:
    """Store TokenResponse fields + user from the backend."""
    now = time.time()
    st.session_state[AUTH_KEY] = {
        "access_token": payload.get("access_token", ""),
        "refresh_token": payload.get("refresh_token", ""),
        "expires_at": now + float(payload.get("expires_in") or 0),
        "user": payload.get("user") or {},
        "obtained_at": now,
    }


def update_tokens(payload: dict[str, Any]) -> None:
    """Merge a refresh response into the existing session (keeps user)."""
    current = auth()
    if current is None:
        set_auth(payload)
        return
    current["access_token"] = payload.get("access_token", current["access_token"])
    current["refresh_token"] = payload.get("refresh_token", current["refresh_token"])
    current["expires_at"] = time.time() + float(payload.get("expires_in") or 0)
    if payload.get("user"):
        current["user"] = payload["user"]
    st.session_state[AUTH_KEY] = current


def clear_auth() -> None:
    st.session_state.pop(AUTH_KEY, None)


def expires_at() -> float | None:
    current = auth()
    return float(current["expires_at"]) if current else None


def seconds_until_expiry() -> float | None:
    exp = expires_at()
    return None if exp is None else exp - time.time()


def is_expired(*, skew: float = 0.0) -> bool:
    exp = expires_at()
    return exp is None or (time.time() + skew) >= exp


def user() -> dict[str, Any]:
    current = auth()
    return (current or {}).get("user") or {}


def role() -> str:
    return str(user().get("role") or "")


def user_name() -> str:
    return str(user().get("name") or user().get("email") or "User")


def user_id() -> str:
    return str(user().get("id") or "")


def ensure_fresh_session() -> None:
    """Proactively refresh an almost-expired access token (silent, best effort).

    Raises nothing: on failure the session is cleared so the login screen appears
    with an explanatory flash instead of a broken page.
    """
    if not is_authenticated():
        return
    if not is_expired(skew=EXPIRY_SKEW_SECONDS):
        return
    from streamlit_app.api.client import ApiError
    from streamlit_app.api.gateway import get_client

    try:
        rescued = get_client().refresh_now()
    except ApiError:
        rescued = False
    if not rescued:
        clear_auth()
        set_flash("Your session expired. Please sign in again.", kind="warning")


def set_flash(message: str, *, kind: str = "info") -> None:
    """Queue a one-shot banner shown on the next render (cleared once read)."""
    st.session_state[FLASH_KEY] = {"message": message, "kind": kind}


def pop_flash() -> dict[str, Any] | None:
    return st.session_state.pop(FLASH_KEY, None)


def flash(message: str, *, kind: str = "info") -> None:
    """Alias kept for readable call sites."""
    set_flash(message, kind=kind)


__all__ = [
    "AUTH_KEY",
    "clear_auth",
    "ensure_fresh_session",
    "expires_at",
    "flash",
    "is_authenticated",
    "is_expired",
    "pop_flash",
    "role",
    "seconds_until_expiry",
    "set_auth",
    "set_flash",
    "update_tokens",
    "user",
    "user_id",
    "user_name",
]
