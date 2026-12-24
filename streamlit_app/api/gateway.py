"""Session-bound API client factory: one ApiClient per browser session.

Wires the generic :class:`~streamlit_app.api.client.ApiClient` to Streamlit session
state: tokens come from :mod:`streamlit_app.state.session`, refreshes are merged
back, and an unrecoverable 401 clears the session so the login screen appears.
"""

from __future__ import annotations

import contextlib
import secrets
from typing import Any

import streamlit as st

from streamlit_app.api.client import ApiClient
from streamlit_app.state import session as ses

_CLIENT_KEY = "myai_api_client"


def get_client() -> ApiClient:
    """Return (and lazily create) the session's API client."""
    existing: ApiClient | None = st.session_state.get(_CLIENT_KEY)
    if existing is not None:
        return existing
    client = ApiClient(
        get_token=lambda: (ses.auth() or {}).get("access_token"),
        get_refresh_token=lambda: (ses.auth() or {}).get("refresh_token"),
        on_tokens=_after_token_refresh,
        on_unauthenticated=_handle_unauthenticated,
    )
    st.session_state[_CLIENT_KEY] = client
    return client


def _after_token_refresh(payload: dict[str, Any]) -> None:
    """Merge rotated tokens and keep the server-side UI session in sync."""
    ses.update_tokens(payload)
    _sync_ui_session()


def _sync_ui_session() -> None:
    """Best-effort: push the token bundle to Redis behind an opaque sid.

    Called after login and after every silent refresh so the stored bundle never
    goes stale; the sid stays in the URL and survives page reloads. Any failure
    here must never break authentication itself - but it is surfaced as a toast
    so a broken persistence path is never silent (it previously failed unnoticed
    while the backend was down, costing the user their session on every reload).
    """
    auth = ses.auth()
    if not auth or not auth.get("access_token"):
        return
    sid = ses.current_sid() or secrets.token_urlsafe(32)
    try:
        resp = get_client().post(
            "/api/v1/auth/ui-session",
            json={
                "sid": sid,
                "access_token": auth.get("access_token") or "",
                "refresh_token": auth.get("refresh_token") or "",
                "expires_at": float(auth.get("expires_at") or 0),
                "user": auth.get("user") or {},
            },
        )
        saved = bool(resp.get("saved", True)) if isinstance(resp, dict) else True
    except Exception:
        saved = False
    # Always keep the sid: the next silent refresh retries the sync once the
    # backend recovers, so a transient outage costs nothing.
    ses.set_sid(sid)
    if not saved:
        st.toast(
            "Reload persistence unavailable (backend/Redis unreachable) - "
            "you will be asked to sign in again after a refresh.",
            icon="⚠️",
        )


def drop_ui_session() -> None:
    """Best-effort: delete the server-side bundle for the current sid (logout)."""
    sid = ses.current_sid()
    if not sid:
        return
    with contextlib.suppress(Exception):
        get_client().delete(f"/api/v1/auth/ui-session/{sid}")


def _handle_unauthenticated() -> None:
    """Called when a refresh could not rescue the session (expired/revoked)."""
    ses.clear_auth()
    ses.clear_sid()  # the stored bundle is dead; stop probing it every rerun
    st.session_state.pop(_CLIENT_KEY, None)
    ses.set_flash("Your session expired. Please sign in again.", kind="warning")


def drop_client() -> None:
    """Close and forget the current client (used on logout)."""
    client: ApiClient | None = st.session_state.pop(_CLIENT_KEY, None)
    if client is not None:
        client.close()


def login(email: str, password: str) -> dict[str, Any]:
    """Authenticate and persist the returned tokens + user in session state."""
    payload = get_client().login(email, password)
    ses.set_auth(payload)
    _sync_ui_session()
    return payload


def logout(*, all_sessions: bool = False) -> None:
    """Best-effort backend logout, then always clear local state."""
    auth = ses.auth() or {}
    refresh_token = auth.get("refresh_token") or None
    with contextlib.suppress(Exception):  # local logout must never fail the UI
        drop_ui_session()
        get_client().logout(refresh_token, all_sessions=all_sessions)
    drop_client()
    ses.clear_auth()
    ses.clear_sid()
