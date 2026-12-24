"""Student results & feedback: declared marks, per-question scores, grievances.

Endpoints: GET /exams/{id}/my-result, GET /student/grievances, POST /grievances,
GET /grievances/{id}.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import esc, fmt_dt, show_error
from streamlit_app.components.mascot import mascot
from streamlit_app.state import session as ses

MIN_REASON = 10


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Student / Results",
        "Results & feedback",
        "Declared marks, AI feedback and teacher remarks - plus grievance tracking.",
    )
    client = get_client()

    try:
        exams = client.get("/api/v1/student/exams") or []
        grievance_payload = client.get("/api/v1/student/grievances")
    except Exception as exc:
        show_error(exc, what="data load")
        return
    grievances = (grievance_payload or {}).get("grievances") or []

    declared = [e for e in exams if e.get("result_declared")]
    tab_results, tab_grievances = st.tabs(["My results", "My grievances"])
    with tab_results:
        _results_tab(declared, client)
    with tab_grievances:
        _grievances_tab(declared, grievances, client)


# ------------------------------------------------------------------ results
def _results_tab(declared: list[dict], client) -> None:
    if not declared:
        mascot("waiting", size=96, caption="No results declared yet.")
        st.caption("Results appear here after your teacher declares them.")
        return

    labels = [f"{e.get('title')} · {e.get('status')}" for e in declared]
    idx = st.selectbox("Exam", range(len(declared)), format_func=lambda i: labels[i])
    exam = declared[idx]

    try:
        result = client.get(f"/api/v1/exams/{exam['id']}/my-result")
    except ApiError as exc:
        show_error(exc, what="result")
        return

    headline, mascot_col = st.columns([4, 1])
    with mascot_col:
        mascot("proud", size=72)
    with headline:
        st.markdown(
            f"## {esc(result.get('total_marks'))} / {esc(result.get('max_marks'))} "
            f"· **{esc(result.get('percentage'))}%**"
        )
        st.caption(
            f"Status `{esc(result.get('status'))}` · revision {esc(result.get('revision'))} · "
            f"declared {fmt_dt(result.get('declared_at'))}"
        )

    if result.get("overall_feedback"):
        theme.section_label("AI feedback")
        st.write(result["overall_feedback"])

    scores = result.get("question_scores") or []
    if scores:
        theme.section_label("Question-wise marks")
        st.dataframe(scores, width="stretch", hide_index=True)

    theme.section_label("Challenge a mark")
    _raise_grievance_form(exam, result, client)


# --------------------------------------------------------------- grievances
def _raise_grievance_form(exam: dict, result: dict, client) -> None:
    scores = [s for s in (result.get("question_scores") or []) if isinstance(s, dict)]
    q_nos = [str(s.get("q_no")) for s in scores if s.get("q_no")]
    if not q_nos:
        st.caption("No question-level scores available to challenge.")
        return
    with st.form(f"grievance_{exam['id']}"):
        q_no = st.selectbox("Question", q_nos)
        reason = st.text_area(
            f"Why is this mark incorrect? (min {MIN_REASON} characters)",
            max_chars=3000,
            height=100,
        )
        submitted = st.form_submit_button("Raise grievance", type="primary")
    if not submitted:
        return
    if len(reason.strip()) < MIN_REASON:
        st.error(f"Please write at least {MIN_REASON} characters.")
        return
    try:
        client.post(
            "/api/v1/grievances",
            json={"exam_id": exam["id"], "q_no": q_no, "reason": reason.strip()},
        )
    except ApiError as exc:
        show_error(exc, what="grievance")
        return
    ses.set_flash(
        "Grievance submitted - your teacher will review it.", kind="success"
    )
    st.rerun()


def _grievances_tab(declared: list[dict], grievances: list[dict], client) -> None:
    if not grievances:
        theme.empty_state("You have not raised any grievances.")
        return
    for grievance in grievances:
        status = str(grievance.get("status") or "")
        with st.expander(
            f"{grievance.get('q_no')} · exam {grievance.get('exam_id')} · {status}"
        ):
            st.caption(f"Raised {fmt_dt(grievance.get('created_at'))}")
            st.write(grievance.get("reason") or "")
            st.caption(
                f"Original marks: {grievance.get('original_marks')} · revised: "
                f"{grievance.get('revised_marks') if grievance.get('revised_marks') is not None else '-'}"
            )
            resolution = grievance.get("resolution") or {}
            if resolution:
                st.markdown("**Teacher decision**")
                st.write(resolution)
            if grievance.get("ai_recommendation"):
                with st.expander("AI recommendation (informational)"):
                    st.json(grievance["ai_recommendation"])


__all__ = ["render"]
