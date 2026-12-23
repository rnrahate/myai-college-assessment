"""Sign-in screen.

The backend has no registration endpoint: accounts are provisioned by an
administrator (or the demo seed), so this screen only offers email + password.
The user's role is taken from the backend JWT response - never chosen here.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api import gateway
from streamlit_app.api.client import ApiError
from streamlit_app.state import session as ses


def render_login() -> None:
    st.markdown(
        '<div class="page-header"><div class="eyebrow">MyAI College</div>'
        '<h1>Sign in</h1><p class="subtitle">Assessment console for teachers and students. '
        "Accounts are provisioned by your administrator.</p></div>",
        unsafe_allow_html=True,
    )

    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email", key="login_email", autocomplete="email")
        password = st.text_input("Password", key="login_password", type="password")
        submitted = st.form_submit_button("Sign in", width="stretch", type="primary")

    if not submitted:
        _connection_hint()
        return

    if not email.strip() or not password:
        st.warning("Enter your email and password.")
        return

    with st.spinner("Signing in..."):
        try:
            gateway.login(email.strip(), password)
        except ApiError as exc:
            st.error(exc.message)
            return
        except Exception:
            st.error("Could not reach the server. Check that the API is running.")
            return

    ses.set_flash(f"Welcome back, {ses.user_name()}.", kind="success")
    st.rerun()


def _connection_hint() -> None:
    """Small offline indicator: ping /health/live so users know the API is reachable."""
    from streamlit_app.api.gateway import get_client

    try:
        get_client().request("GET", "/health/live", auth=False, retry_safe=True, timeout=4)
        st.caption("API: connected")
    except ApiError:
        st.caption("API: unreachable - start the backend (`uv run uvicorn app.main:app`)")
