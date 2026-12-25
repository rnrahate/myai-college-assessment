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

# Signed-out routing: the workspace overview is a public landing page; every other
# route requires a session and shows the sign-in screen.
_PUBLIC_URL_PATHS = frozenset({"teacher_overview", "student_overview"})
_LAST_ROUTE_KEY = "_signed_out_from"
_SHOW_LOGIN_KEY = "_show_login"


def _current_route() -> str:
    """The ``st.Page`` url_path addressed by the URL (``""`` when absent)."""
    return str(st.query_params.get("page") or "").strip()


def _logged_out_route() -> str:
    """Route to evaluate while signed out: URL first, then where sign-out happened."""
    return _current_route() or str(st.session_state.get(_LAST_ROUTE_KEY) or "")


def _restore_ui_session() -> None:
    """Reload survival: re-adopt the server-side token bundle for the URL's sid.

    The browser only ever holds an opaque sid; the bundle itself lives in Redis
    behind GET /auth/ui-session/{sid} (TTL-bound). A 404 (expired/revoked) clears
    the sid so we stop probing; transport errors keep the sid for the next run.
    """
    sid = ses.current_sid()
    if not sid or ses.is_authenticated():
        return
    try:
        bundle = get_client().get(f"/api/v1/auth/ui-session/{sid}")
    except Exception as exc:  # restore is strictly best-effort
        from streamlit_app.api.client import ApiError

        if isinstance(exc, ApiError) and exc.status_code == 404:
            ses.clear_sid()
        return
    if isinstance(bundle, dict) and bundle.get("access_token"):
        ses.restore_auth(bundle)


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
        if st.button("← View workspace overview", key="back_to_overview"):
            st.session_state[_LAST_ROUTE_KEY] = "teacher_overview"
            st.session_state.pop(_SHOW_LOGIN_KEY, None)
            st.query_params["page"] = "teacher_overview"
            st.rerun()
    with right:
        from streamlit_app.components.mascot import mascot

        mascot("idle", size=150, caption="MyAI - your assessment assistant")


def _public_overview() -> None:
    """Logged-out landing: what this workspace does for each role + sign-in CTA."""
    from streamlit_app.components.mascot import mascot
    from streamlit_app.screens.login import connection_hint

    theme.page_header(
        "MyAI College",
        "Assessment workspace",
        "Agentic AI assessment - from question paper to declared results.",
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        theme.section_label("For teachers")
        st.markdown(
            "- Create exam drafts, upload the question paper and answer key\n"
            "- AI preparation (OCR + extraction) against a rubric you approve\n"
            "- Exams open and close on schedule; AI evaluation with your review\n"
            "- Declare results and handle grievances in one place"
        )
        theme.section_label("For students")
        st.markdown(
            "- See open and upcoming exams for your enrolled classes\n"
            "- Upload answer sheets and watch processing live\n"
            "- Get declared results with feedback and raise grievances"
        )
        if st.button("Sign in", type="primary", key="public_sign_in", width="stretch"):
            st.session_state[_SHOW_LOGIN_KEY] = True
            st.rerun()
        connection_hint()
    with right:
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
            # Remember where sign-out happened so the signed-out route decides
            # between the public overview and the sign-in screen.
            st.session_state[_LAST_ROUTE_KEY] = _current_route() or f"{role}_overview"
            logout()
            ses.set_flash("Signed out.", kind="success")
            st.rerun()
        st.caption("API-only client · v1.0.0")


def main() -> None:
    _render_flash()
    if not ses.is_authenticated():
        _restore_ui_session()
    ses.ensure_fresh_session()

    if not ses.is_authenticated():
        route = _logged_out_route()
        if route in _PUBLIC_URL_PATHS and not st.session_state.get(_SHOW_LOGIN_KEY):
            _public_overview()
        else:
            _login_gate()
        return

    # Signed-in runs start from a clean signed-out routing state.
    st.session_state.pop(_SHOW_LOGIN_KEY, None)
    st.session_state.pop(_LAST_ROUTE_KEY, None)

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

    # st.navigation rewrites the URL to a bare path on every page change and
    # drops unknown query params, silently stripping ?sid= after the first
    # sidebar click (owner's reload->login defect). Re-stamp it from the
    # session-state backup; the write enqueues page_info_changed and does not
    # trigger a rerun.
    sid = ses.current_sid()
    if sid:
        st.query_params[ses.SID_PARAM] = sid


if __name__ == "__main__":
    main()
