"""Teacher overview: class/exam metrics, status chart, pending review queue.

Endpoints: GET /dashboards/teacher, GET /notifications (unread badge).
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.charts import donut_chart
from streamlit_app.components.helpers import esc, fmt_dt, goto, show_error
from streamlit_app.components.mascot import mascot, mood_for
from streamlit_app.state import session as ses


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Teacher / Overview",
        "Classroom overview",
        "Live counts from the backend - preparation, evaluation and review queues.",
    )
    client = get_client()

    try:
        dash = client.get("/api/v1/teacher/dashboard")
    except Exception as exc:  # ApiError covers auth too (session cleared on 401)
        show_error(exc, what="dashboard")
        return

    counts: dict[str, int] = dash.get("exam_counts_by_status") or {}
    pending = dash.get("pending_review_exams") or []
    recent = dash.get("recent_exams") or []
    unread = int(dash.get("unread_notifications") or 0)

    # ---------------------------------------------------------- metric row
    total_exams = sum(counts.values())
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        theme.card(
            f'<div class="meta">Classes</div><h4 class="mono">{esc(dash.get("class_count", 0))}</h4>'
        )
    with c2:
        theme.card(
            f'<div class="meta">Exams total</div><h4 class="mono">{esc(total_exams)}</h4>'
        )
    with c3:
        theme.card(
            f'<div class="meta">Awaiting review</div><h4 class="mono">{esc(len(pending))}</h4>'
        )
    with c4:
        theme.card(
            f'<div class="meta">Open for students</div>'
            f'<h4 class="mono">{esc(counts.get("OPEN", 0))}</h4>'
        )
    with c5:
        theme.card(
            f'<div class="meta">Unread notifications</div><h4 class="mono">{esc(unread)}</h4>'
        )

    left, right = st.columns([3, 2], gap="medium")

    # ------------------------------------------------------ status distribution
    with left:
        theme.section_label("Exams by lifecycle status")
        if counts:
            fig = donut_chart(list(counts), list(counts.values()))
            fig.update_layout(height=300, margin=dict(l=8, r=8, t=32, b=8))
            st.plotly_chart(fig, width="stretch", key="donut_status", config={"displayModeBar": False})
        else:
            theme.empty_state("No exams yet - create one from Exam management.")

    # ---------------------------------------------------------- review queue
    with right:
        theme.section_label("Needs your review")
        if pending:
            for item in pending:
                title = esc(item.get("title") or item.get("exam_id") or "Exam")
                status = esc(item.get("status") or "")
                theme.card(
                    f'<h4>{title}</h4>'
                    f'<div class="meta mono">{esc(item.get("exam_id", ""))}</div>'
                    f'<div class="meta">Status: {status} · updated {fmt_dt(item.get("updated_at"))}</div>'
                )
                if st.button(
                    "Open workspace", key=f"pending_ws_{item.get('exam_id')}", width="stretch"
                ):
                    st.session_state["selected_exam_id"] = item.get("exam_id")
                    goto("exam_workspace")
        else:
            theme.empty_state("Nothing waiting for review.")

    # ----------------------------------------------------------- recent exams
    theme.section_label("Recent exams")
    if recent:
        for item in recent:
            cols = st.columns([5, 2, 2, 2, 1, 2])
            with cols[0]:
                st.markdown(f"**{esc(item.get('title') or 'Untitled')}**")
                st.caption(f"`{esc(item.get('exam_id') or item.get('id') or '')}`")
            with cols[1]:
                st.write(f"`{esc(item.get('status') or '')}`")
            with cols[2]:
                st.caption(fmt_dt(item.get("updated_at") or item.get("created_at")))
            with cols[3]:
                st.caption(f"Max: {esc(item.get('max_marks') or '-')}")
            with cols[4]:
                mood = mood_for(str(item.get("status") or ""))
                mascot(mood, size=44)
            with cols[5]:
                if st.button("Open", key=f"recent_ws_{item.get('exam_id') or item.get('id')}"):
                    st.session_state["selected_exam_id"] = item.get("exam_id") or item.get("id")
                    goto("exam_workspace")
            st.divider()
    else:
        theme.empty_state("No exams yet.")

    st.caption(f"Signed in as {ses.user_name()}.")
