"""Student overview: open/upcoming exams, declared results, grievance counters.

Endpoint: GET /student/dashboard.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import esc, fmt_dt, goto, show_error
from streamlit_app.components.mascot import mascot


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Student / Overview",
        "Your assessment desk",
        "Open exams, upcoming deadlines and declared results - straight from the backend.",
    )
    client = get_client()
    try:
        dash = client.get("/api/v1/student/dashboard")
    except Exception as exc:
        show_error(exc, what="dashboard")
        return

    open_exams = dash.get("open_exams") or []
    upcoming = dash.get("upcoming_exams") or []
    declared = dash.get("declared_results") or []

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        theme.card(f'<div class="meta">Open exams</div><h4 class="mono">{len(open_exams)}</h4>')
    with c2:
        theme.card(f'<div class="meta">Upcoming</div><h4 class="mono">{len(upcoming)}</h4>')
    with c3:
        theme.card(f'<div class="meta">Results declared</div><h4 class="mono">{len(declared)}</h4>')
    with c4:
        theme.card(
            f'<div class="meta">Open grievances</div><h4 class="mono">{dash.get("open_grievances", 0)}</h4>'
        )
    with c5:
        theme.card(
            f'<div class="meta">Unread notifications</div>'
            f'<h4 class="mono">{dash.get("unread_notifications", 0)}</h4>'
        )

    left, right = st.columns([3, 2], gap="medium")
    with left:
        theme.section_label("Open now - upload before the deadline")
        if open_exams:
            for item in open_exams:
                theme.card(
                    f'<h4>{esc(item.get("title"))}</h4>'
                    f'<div class="meta">{esc(item.get("exam_type"))} · deadline '
                    f'{fmt_dt(item.get("deadline_at"))}</div>'
                    f'<div class="meta">Question paper: '
                    f'{"available" if item.get("has_question_paper") else "not yet"}</div>'
                )
                st.write("")
        else:
            theme.empty_state("No open exams right now.")

        theme.section_label("Upcoming")
        if upcoming:
            for item in upcoming:
                st.markdown(
                    f"- **{esc(item.get('title'))}** opens {fmt_dt(item.get('opens_at'))} "
                    f"(deadline {fmt_dt(item.get('deadline_at'))})"
                )
        else:
            st.caption("Nothing scheduled.")

    with right:
        theme.section_label("Declared results")
        if declared:
            for item in declared:
                theme.card(
                    f'<div class="meta mono">{esc(item.get("exam_id"))}</div>'
                    f'<h4 class="mono">{esc(item.get("total_marks"))} / '
                    f'{esc(item.get("max_marks"))} · {esc(item.get("percentage"))}%</h4>'
                    f'<div class="meta">Declared {fmt_dt(item.get("declared_at"))}</div>'
                )
                st.write("")
            if st.button("Open results & feedback"):
                goto("student_results")
        else:
            mascot("waiting", size=88, caption="No results declared yet.")
        if st.button("Go to My exams"):
            goto("student_exams")


__all__ = ["render"]
