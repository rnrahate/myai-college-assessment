"""MyAI College V1 - Streamlit entrypoint (Phase 10).

Run with:  uv run streamlit run streamlit_app/app.py

Responsibilities: theme bootstrap, auth gate, one-shot flash banners, role-based
navigation (role always comes from the backend JWT - never user-selected) and
the logout affordance. All data flows through the centralized httpx client.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from streamlit_app.api.gateway import get_client, logout  # noqa: E402
from streamlit_app.components import theme  # noqa: E402
from streamlit_app.state import session as ses  # noqa: E402

st.set_page_config(
    page_title="MyAI College",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

theme.inject_css()


def _render_flash() -> None:
    """Show any queued one-shot message (login errors, session expiry...)."""
    flash = ses.pop_flash()
    if not flash:
        return
    kind = flash.get("kind", "info")
    if kind == "error":
        st.error(flash["message"])
    elif kind == "warning":
        st.warning(flash["message"])
    elif kind == "success":
        st.success(flash["message"])
    else:
        st.info(flash["message"])


def _login_gate() -> None:
    """Render the sign-in screen (backend-only registration: no sign-up form)."""
    from streamlit_app.screens.login import render_login

    left, right = st.columns([3, 2], gap="large")
    with left:
        render_login()
    with right:
        from streamlit_app.components.mascot import mascot

        st.write("")
        st.write("")
        mascot("idle", size=150, caption="MyAI - your assessment assistant")


def _role_pages(role: str) -> dict[str, list]:
    """Build the navigation tree for a backend-provided role."""
    from streamlit_app.screens import (
        evaluation,
        exam_workspace,
        notifications,
        results,
        student_exams,
        student_overview,
        student_results,
        teacher_exams,
        teacher_overview,
    )

    if role == "teacher":
        return {
            "Overview": [
                st.Page(
                    teacher_overview.render,
                    title="Overview",
                    icon=":material/dashboard:",
                    url_path="teacher_overview",
                    default=True,
                )
            ],
            "Exams": [
                st.Page(
                    teacher_exams.render,
                    title="Exam management",
                    icon=":material/assignment:",
                    url_path="teacher_exams",
                ),
                st.Page(
                    exam_workspace.render,
                    title="Exam workspace",
                    icon=":material/tune:",
                    url_path="exam_workspace",
                ),
            ],
            "Review": [
                st.Page(
                    evaluation.render,
                    title="AI evaluation",
                    icon=":material/robot:",
                    url_path="evaluation",
                ),
                st.Page(
                    results.render,
                    title="Results & grievances",
                    icon=":material/fact_check:",
                    url_path="results",
                ),
            ],
            "Account": [
                st.Page(
                    notifications.render,
                    title="Notifications",
                    icon=":material/notifications:",
                    url_path="notifications",
                )
            ],
        }
    if role == "student":
        return {
            "Overview": [
                st.Page(
                    student_overview.render,
                    title="Overview",
                    icon=":material/dashboard:",
                    url_path="student_overview",
                    default=True,
                )
            ],
            "Exams": [
                st.Page(
                    student_exams.render,
                    title="My exams",
                    icon=":material/quiz:",
                    url_path="student_exams",
                )
            ],
            "Results": [
                st.Page(
                    student_results.render,
                    title="Results & feedback",
                    icon=":material/stars:",
                    url_path="student_results",
                )
            ],
            "Account": [
                st.Page(
                    notifications.render,
                    title="Notifications",
                    icon=":material/notifications:",
                    url_path="notifications",
                )
            ],
        }
    return {}


def _sidebar(role: str, name: str) -> None:
    with st.sidebar:
        st.markdown("### MyAI College")
        st.caption(f"Signed in as **{name}** · `{role}`")
        st.caption("Assessment console")
        st.divider()
        if st.button("Sign out", width="stretch", key="logout_btn"):
            logout()
            ses.set_flash("Signed out.", kind="success")
            st.rerun()
        st.caption("API-only client · v1.0.0")


def main() -> None:
    _render_flash()
    ses.ensure_fresh_session()

    if not ses.is_authenticated():
        _login_gate()
        return

    role = ses.role()
    name = ses.user_name()
    _sidebar(role, name)

    pages = _role_pages(role)
    if not pages:
        st.info("This account type has no console view. Contact your administrator.")
        if st.button("Sign out"):
            logout()
            st.rerun()
        return

    # Expose this run's st.Page objects so pages can navigate via helpers.goto()
    # (st.switch_page only accepts Page objects or file paths, not titles).
    st.session_state["_nav_pages"] = {
        page.url_path: page for section in pages.values() for page in section
    }

    # Warm the session token (proactive refresh) before pages fetch data.
    with contextlib.suppress(Exception):  # ApiError surfaces in pages instead
        get_client()

    navigation = st.navigation(pages)
    navigation.run()


if __name__ == "__main__":
    main()
