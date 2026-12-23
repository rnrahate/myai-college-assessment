"""Notifications (both roles): unread inbox, mark read / read-all.

Endpoints: GET /notifications, POST /notifications/{id}/read,
POST /notifications/read-all.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import esc, fmt_dt, show_error


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Account / Notifications",
        "Notifications",
        "Backend-generated alerts for preparation, review, results and grievances.",
    )
    client = get_client()

    try:
        payload = client.get("/api/v1/notifications")
    except ApiError as exc:
        show_error(exc, what="notifications")
        return

    notifications = payload.get("notifications") or []
    unread = int(payload.get("unread") or 0)

    head, actions = st.columns([3, 2])
    with head:
        st.markdown(f"**{unread} unread** of {len(notifications)} total")
    with actions:
        if st.button("Mark all as read", disabled=unread == 0, key="read_all"):
            try:
                client.post("/api/v1/notifications/read-all")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="mark all read")

    if not notifications:
        theme.empty_state("No notifications.")
        return

    for note in notifications:
        is_unread = not note.get("read")
        tone = "warm" if is_unread else ""
        cols = st.columns([6, 2])
        with cols[0]:
            marker = "● " if is_unread else ""
            theme.card(
                f'<h4>{marker}{esc(note.get("title"))}</h4>'
                f'<div class="meta">{esc(note.get("type"))} · {fmt_dt(note.get("created_at"))}</div>'
                f"<div>{esc(note.get('body'))}</div>",
                tone=tone,
            )
        with cols[1]:
            if is_unread and st.button(
                "Mark read", key=f"read_{note.get('id')}", width="stretch"
            ):
                try:
                    client.post(f"/api/v1/notifications/{note['id']}/read")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc, what="mark read")
        st.write("")


__all__ = ["render"]
