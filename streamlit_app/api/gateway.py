"""Session-bound API client factory: one ApiClient per browser session.

Wires the generic :class:`~streamlit_app.api.client.ApiClient` to Streamlit session
state: tokens come from :mod:`streamlit_app.state.session`, refreshes are merged
back, and an unrecoverable 401 clears the session so the login screen appears.
"""

from __future__ import annotations

import contextlib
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
        on_tokens=ses.update_tokens,
        on_unauthenticated=_handle_unauthenticated,
    )
    st.session_state[_CLIENT_KEY] = client
    return client


def _handle_unauthenticated() -> None:
    """Called when a refresh could not rescue the session (expired/revoked)."""
    ses.clear_auth()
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
    return payload


def logout(*, all_sessions: bool = False) -> None:
    """Best-effort backend logout, then always clear local state."""
    auth = ses.auth() or {}
    refresh_token = auth.get("refresh_token") or None
    with contextlib.suppress(Exception):  # local logout must never fail the UI
        get_client().logout(refresh_token, all_sessions=all_sessions)
    drop_client()
    ses.clear_auth()
