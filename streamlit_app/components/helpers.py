"""Formatting + error-rendering helpers shared by all pages."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import streamlit as st

from streamlit_app.api.client import ApiError


def esc(value: Any) -> str:
    """HTML-escape any backend value before it enters unsafe HTML."""
    return html.escape(str(value if value is not None else ""))


def fmt_dt(value: Any, *, empty: str = "-") -> str:
    """Format an ISO timestamp (or datetime) for display; '-' when absent."""
    if value in (None, ""):
        return empty
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    elif isinstance(value, datetime):
        parsed = value
    else:
        return str(value)
    return parsed.strftime("%d %b %Y, %H:%M")


def fmt_dt_short(value: Any, *, empty: str = "-") -> str:
    text = fmt_dt(value, empty=empty)
    return text if text == empty else text[:-6] if len(text) > 16 else text


def show_error(exc: Exception, *, what: str = "operation") -> None:
    """Render an ApiError (or unexpected failure) without leaking a traceback."""
    if isinstance(exc, ApiError):
        detail = ""
        if exc.request_id:
            detail = f" (ref `{exc.request_id}`)"
        st.error(f"Could not complete the {what}: {exc.message}{detail}")
    else:
        st.error(f"Could not complete the {what}. Unexpected client error.")


def metric(label: str, value: Any, *, delta: str | None = None) -> None:
    st.metric(label=label, value=value, delta=delta)


def empty_state(message: str) -> None:
    """Neutral empty-state row (emoji icon; material shortcodes don't render
    inside unsafe-allow-HTML blocks). Left-aligned so it sits directly under its
    heading instead of floating in the middle of the column."""
    st.markdown(
        f'<div class="card warm empty-state">'
        f"\U0001f4e5 &nbsp;{esc(message)}</div>",
        unsafe_allow_html=True,
    )


def goto(url_path: str) -> None:
    """Navigate to a page registered by ``app.py``, matched by its ``st.Page`` url_path.

    ``st.switch_page(str)`` resolves FILE PATHS only (Streamlit >= 1.55), so it can
    never match programmatic ``st.Page`` callables. Instead ``app.py`` registers the
    Page objects of the current run in ``st.session_state['_nav_pages']`` and we hand
    the actual object to ``st.switch_page``.
    """
    page = st.session_state.get("_nav_pages", {}).get(url_path)
    if page is None:
        st.error(f"Navigation target '{url_path}' is not registered.")
        return
    st.switch_page(page)


def notice(message: str, *, tone: str = "warm") -> None:
    st.markdown(f'<div class="card {tone}">{message}</div>', unsafe_allow_html=True)
