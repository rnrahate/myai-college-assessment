"""JWT session state: token storage, expiry, role bootstrap and one-shot flash messages.

Tokens live only in `st.session_state` (server-side, per browser session) - never in
URLs, never logged, never persisted to disk. The role used for navigation comes from
the backend login/me response; the frontend never asks the user to pick a role.

Reload survival: the browser keeps only an opaque ``sid`` (>=32 random chars) in the
URL query string; the token bundle itself lives server-side in Redis behind
``GET /auth/ui-session/{sid}`` (TTL-bound). A page reload re-adopts the bundle, so
the console does not bounce users back to the sign-in screen.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import streamlit as st

AUTH_KEY = "myai_auth"
FLASH_KEY = "myai_flash"
SID_PARAM = "sid"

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


# ------------------------------------------------------------------ reload survival (sid in URL)
_SID_STATE_KEY = "_ui_sid"  # session-state copy: survives reruns + navigation


def current_sid() -> str:
    """Opaque session reference: URL first, session-state fallback.

    ``st.navigation`` rewrites the URL to a bare path on every page change and
    drops unknown query params, and the server then repopulates query params
    from that stripped URL - so the URL copy alone is lost after the first
    sidebar click (owner's reload->login defect). The session-state copy
    survives reruns (including navigation) and is re-stamped into the URL each
    run; on a real page reload the URL copy is what the restore reads.
    """
    try:
        sid = str(st.query_params.get(SID_PARAM) or "").strip()
    except Exception:
        sid = ""
    if sid:
        with contextlib.suppress(Exception):
            st.session_state[_SID_STATE_KEY] = sid
        return sid
    try:
        return str(st.session_state.get(_SID_STATE_KEY) or "").strip()
    except Exception:
        return ""


def set_sid(sid: str) -> None:
    """Best-effort: keep the sid in URL + session state so a reload can restore it."""
    with contextlib.suppress(Exception):
        st.session_state[_SID_STATE_KEY] = sid
    with contextlib.suppress(Exception):
        st.query_params[SID_PARAM] = sid


def clear_sid() -> None:
    with contextlib.suppress(Exception):
        st.session_state.pop(_SID_STATE_KEY, None)
    with contextlib.suppress(Exception):
        if SID_PARAM in st.query_params:
            del st.query_params[SID_PARAM]


def restore_auth(bundle: dict[str, Any]) -> None:
    """Adopt a server-side UI session bundle (``GET /auth/ui-session/{sid}``)."""
    st.session_state[AUTH_KEY] = {
        "access_token": str(bundle.get("access_token") or ""),
        "refresh_token": str(bundle.get("refresh_token") or ""),
        "expires_at": float(bundle.get("expires_at") or 0),
        "user": bundle.get("user") or {},
        "obtained_at": time.time(),
    }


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
        # Drop the reload sid too: the stored bundle is dead, so probing it again
        # on every rerun would only replay restore -> failed refresh -> flash.
        clear_sid()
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
    "SID_PARAM",
    "clear_auth",
    "clear_sid",
    "current_sid",
    "ensure_fresh_session",
    "expires_at",
    "flash",
    "is_authenticated",
    "is_expired",
    "pop_flash",
    "restore_auth",
    "role",
    "seconds_until_expiry",
    "set_auth",
    "set_flash",
    "set_sid",
    "update_tokens",
    "user",
    "user_id",
    "user_name",
]
