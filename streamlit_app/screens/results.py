"""Results & grievances: declared results, explicit declaration, grievance triage.

Endpoints: GET /exams/{id}/results, POST /exams/{id}/declare-results,
GET /exams/{id}/grievances, GET /grievances/{id}, PATCH /grievances/{id}.

Declaration is always an explicit confirmed action - the backend refuses to
publish automatically, and so does this UI.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.charts import score_distribution
from streamlit_app.components.helpers import esc, fmt_dt, show_error
from streamlit_app.components.mascot import mascot
from streamlit_app.state import session as ses


def _pick_exam(client) -> tuple[str | None, dict]:
    try:
        payload = client.get("/api/v1/exams")
        exams = payload.get("exams", []) if isinstance(payload, dict) else []
    except ApiError as exc:
        show_error(exc, what="exam list")
        return None, {}
    if not exams:
        theme.empty_state("No exams yet.")
        return None, {}
    labels = [f"{e.get('title')} · {e.get('status')}" for e in exams]
    idx = st.selectbox("Exam", range(len(exams)), format_func=lambda i: labels[i], key="res_exam")
    return str(exams[idx]["id"]), exams[idx]


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Teacher / Review",
        "Results & grievances",
        "Declare results explicitly, then triage student grievances with a justified decision.",
    )
    client = get_client()
    exam_id, exam = _pick_exam(client)
    if not exam_id:
        return

    tab_results, tab_grievances = st.tabs(["Results", "Grievances"])
    with tab_results:
        _results_tab(exam_id, exam, client)
    with tab_grievances:
        _grievances_tab(exam_id, client)


# --------------------------------------------------------------------- results
def _results_tab(exam_id: str, exam: dict, client) -> None:
    try:
        results = client.get(f"/api/v1/exams/{exam_id}/results") or []
    except ApiError as exc:
        show_error(exc, what="results")
        results = []

    status = str(exam.get("status"))
    theme.badge(status, status)
    st.caption(
        f"Deadline {fmt_dt(exam.get('deadline_at'))} · grievance ends "
        f"{fmt_dt(exam.get('grievance_deadline_at'))}"
    )

    if status in {"CLOSED", "EVALUATING", "REVIEW_PENDING"}:
        st.info(
            "Results are published only by explicit declaration, and only when every valid "
            "submission is evaluated with no unresolved review flags."
        )
        with st.form("declare_results"):
            notes = st.text_area("Declaration notes (optional)", max_chars=2000, height=80)
            confirm = st.checkbox("I confirm results are final and reviewed")
            submitted = st.form_submit_button("Declare results", type="primary", disabled=not confirm)
        if submitted:
            try:
                client.post(
                    f"/api/v1/exams/{exam_id}/declare-results",
                    json={"confirm": True, "notes": notes.strip()},
                )
                mascot("celebrate", size=64, caption="Results declared - students notified.")
                ses.set_flash("Results declared - students notified.", kind="success")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="declaration")
        return

    if not results:
        theme.empty_state("No results yet for this exam.")
        return

    # ---------------------------------------------------------- score chart
    buckets = {"0-39": 0, "40-59": 0, "60-74": 0, "75-89": 0, "90-100": 0}
    for r in results:
        pct = r.get("percentage")
        if pct is None:
            continue
        value = float(pct)
        key = (
            "0-39" if value < 40 else
            "40-59" if value < 60 else
            "60-74" if value < 75 else
            "75-89" if value < 90 else
            "90-100"
        )
        buckets[key] += 1
    fig = score_distribution(buckets, title="Score distribution (declared results)")
    fig.update_layout(height=260)
    st.plotly_chart(fig, width="stretch", key="results_hist", config={"displayModeBar": False})

    rows = []
    for r in results:
        rows.append(
            {
                "student": r.get("student_id"),
                "marks": f"{r.get('total_marks')}/{r.get('max_marks')}",
                "percent": r.get("percentage"),
                "status": r.get("status"),
                "revision": r.get("revision"),
                "declared": fmt_dt(r.get("declared_at")),
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)

    with st.expander("Feedback detail for one student"):
        labels = [str(r.get("student_id")) for r in results]
        idx = st.selectbox("Student", range(len(results)), format_func=lambda i: labels[i])
        chosen = results[idx]
        if chosen.get("overall_feedback"):
            st.write(chosen["overall_feedback"])
        else:
            st.caption("No overall feedback recorded.")
        scores = chosen.get("question_scores") or []
        if scores:
            st.dataframe(scores, width="stretch", hide_index=True)


# ------------------------------------------------------------------ grievances
def _grievances_tab(exam_id: str, client) -> None:
    try:
        payload = client.get(f"/api/v1/exams/{exam_id}/grievances")
        grievances = payload.get("grievances") or []
    except ApiError as exc:
        show_error(exc, what="grievances")
        return

    if not grievances:
        theme.empty_state("No grievances for this exam.")
        return

    labels = [
        f"{g.get('q_no')} · {g.get('student_id')} · {g.get('status')}" for g in grievances
    ]
    idx = st.selectbox("Grievance", range(len(grievances)), format_func=lambda i: labels[i])
    grievance = grievances[idx]

    try:
        detail = client.get(f"/api/v1/grievances/{grievance['id']}")
    except ApiError as exc:
        show_error(exc, what="grievance detail")
        return

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Question {esc(detail.get('q_no'))}** · `{esc(detail.get('status'))}`")
        st.caption(f"Student `{esc(detail.get('student_id'))}` · raised {fmt_dt(detail.get('created_at'))}")
        st.markdown("**Reason**")
        st.write(detail.get("reason") or "")
        st.caption(
            f"Original marks: {detail.get('original_marks')} · revised: "
            f"{detail.get('revised_marks') if detail.get('revised_marks') is not None else '-'}"
        )
        resolution = detail.get("resolution") or {}
        if resolution:
            st.markdown("**Resolution**")
            st.write(resolution)

    with right:
        if str(detail.get("status")).upper() not in {"OPEN", "PENDING", "RAISED"}:
            st.caption("This grievance is already resolved.")
            mascot("proud", size=56, caption="Resolved")
            return
        theme.section_label("Resolve")
        with st.form(f"resolve_{detail['id']}"):
            decision = st.selectbox("Decision", ["UPHELD", "REJECTED"])
            revised = st.number_input(
                "Revised marks (required when UPHELD)",
                min_value=0.0,
                max_value=1000.0,
                value=float(detail.get("original_marks") or 0),
                step=0.25,
            )
            justification = st.text_area("Justification (min 5 chars)", max_chars=3000, height=90)
            submitted = st.form_submit_button("Resolve grievance", type="primary")
        if submitted:
            if len(justification.strip()) < 5:
                st.error("Provide a justification (at least 5 characters).")
                return
            body = {
                "decision": decision,
                "justification": justification.strip(),
            }
            if decision == "UPHELD":
                body["revised_marks"] = revised
            try:
                client.patch(f"/api/v1/grievances/{detail['id']}", json=body)
                mascot("celebrate", size=56, caption="Grievance resolved")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="resolution")


__all__ = ["render"]
