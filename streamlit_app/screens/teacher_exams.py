"""Teacher exam management: list, create (draft), document upload, prepare.

Endpoints: GET/POST /exams, DELETE /exams/{id}, POST /exams/{id}/question-paper,
POST /exams/{id}/answer-key, POST /exams/{id}/prepare, GET /academics/*.

Opening/closing is TIME-DRIVEN by the backend scheduler (open_due_exams /
close_overdue_exams) - the UI never fakes a manual open button that does not exist.
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import esc, fmt_dt, goto, show_error
from streamlit_app.config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_MB

EXAM_STATUSES = [
    "DRAFT",
    "PREPARING",
    "READY",
    "OPEN",
    "CLOSED",
    "EVALUATING",
    "REVIEW_PENDING",
    "RESULTS_DECLARED",
    "GRIEVANCE_PERIOD",
    "ARCHIVED",
]


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Teacher / Exams",
        "Exam management",
        "Create drafts, upload the question paper and answer key, then start AI preparation.",
    )
    client = get_client()

    # ------------------------------------------------------------------ list
    status_filter = st.selectbox(
        "Filter by status",
        ["All", *EXAM_STATUSES],
        key="exam_status_filter",
        index=0,
    )
    try:
        payload = client.get("/api/v1/exams")
        exams = payload.get("exams", []) if isinstance(payload, dict) else []
    except Exception as exc:
        show_error(exc, what="exam list")
        exams = []
    if status_filter != "All":
        exams = [e for e in exams if e.get("status") == status_filter]

    if not exams:
        theme.empty_state("No exams match this filter.")

    for exam in exams:
        _exam_row(exam, client)

    theme.section_label("Create a new exam")
    _create_form(client)


def _exam_row(exam: dict, client) -> None:
    tid = str(exam.get("id") or "")
    cols = st.columns([4, 1.4, 2.2, 2.2, 2.4])
    with cols[0]:
        st.markdown(f"**{esc(exam.get('title'))}**")
        st.caption(f"`{esc(tid)}` · {esc(exam.get('exam_type'))} · max {esc(exam.get('max_marks'))}")
    with cols[1]:
        theme.badge(str(exam.get("status") or ""), str(exam.get("status") or ""))
    with cols[2]:
        st.caption(f"Opens: {fmt_dt(exam.get('opens_at'))}")
        st.caption(f"Deadline: {fmt_dt(exam.get('deadline_at'))}")
    with cols[3]:
        st.caption(f"Grievance until: {fmt_dt(exam.get('grievance_deadline_at'))}")
        st.caption(f"Questions v{esc(exam.get('questions_version'))} · rubric v{esc(exam.get('rubric_version'))}")
    with cols[4]:
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Workspace", key=f"ws_{tid}", width="stretch"):
                st.session_state["selected_exam_id"] = tid
                st.session_state["selected_exam_title"] = str(exam.get("title") or "")
                goto("exam_workspace")
        with b2:
            if exam.get("status") == "DRAFT":
                _delete_draft_button(tid, exam.get("title") or "", client)
            else:
                st.caption("Automatic lifecycle")

    warnings = exam.get("validation_warnings") or []
    if warnings:
        st.warning(" · ".join(str(w) for w in warnings))
    st.divider()


def _delete_draft_button(exam_id: str, title: str, client) -> None:
    key = f"del_{exam_id}"
    if st.session_state.get(key):
        st.error("Delete permanently?")
        c1, c2 = st.columns(2)
        if c1.button("Yes, delete", key=f"del_yes_{exam_id}", type="primary"):
            try:
                client.delete(f"/api/v1/exams/{exam_id}")
                st.session_state[key] = False
                st.session_state.pop("selected_exam_id", None)
                st.toast(f"Deleted '{title}'.")
                st.rerun()
            except Exception as exc:
                show_error(exc, what="delete")
        if c2.button("Cancel", key=f"del_no_{exam_id}"):
            st.session_state[key] = False
            st.rerun()
        return
    if st.button("Delete", key=f"del_btn_{exam_id}", width="stretch"):
        st.session_state[key] = True
        st.rerun()


def _create_form(client) -> None:
    try:
        classes = client.get("/api/v1/academics/classes")
        subjects = client.get("/api/v1/academics/subjects")
    except Exception as exc:
        show_error(exc, what="academic directory")
        return
    if not classes or not subjects:
        theme.empty_state("No classes/subjects available - ask your administrator to seed data.")
        return

    class_ids = [c["id"] for c in classes]
    class_labels = [
        f"{c.get('name')} · {c.get('subject_name') or '-'} · {c.get('student_count')} students"
        for c in classes
    ]
    subject_ids = [s["id"] for s in subjects]
    subject_labels = [f"{s.get('name')} ({s.get('code')})" for s in subjects]

    with st.form("create_exam_form"):
        st.markdown("**Basics**")
        c1, c2, c3 = st.columns(3)
        with c1:
            class_idx = st.selectbox("Class", range(len(classes)), format_func=lambda i: class_labels[i])
            subject_idx = st.selectbox(
                "Subject", range(len(subjects)), format_func=lambda i: subject_labels[i]
            )
        with c2:
            title = st.text_input("Title", max_chars=200, placeholder="Mid-term assessment")
            exam_type = st.selectbox("Type", ["assignment", "quiz", "midterm", "final", "test"])
        with c3:
            max_marks = st.number_input("Max marks", min_value=1.0, max_value=1000.0, value=50.0, step=5.0)
            st.caption(f"Auto-assigned class: {class_labels[class_idx].split(' · ')[0]}")

        st.markdown("**Schedule** (opens < deadline < grievance end)")
        d1, d2, d3 = st.columns(3)
        base = datetime.now(UTC).replace(tzinfo=None) + timedelta(days=1)
        with d1:
            od = st.date_input("Opens (date)", value=base.date(), key="c_open_d")
            ot = st.time_input("Opens (time)", value=time(9, 0), key="c_open_t")
        with d2:
            dd = st.date_input("Deadline (date)", value=(base + timedelta(days=2)).date(), key="c_dead_d")
            dt_ = st.time_input("Deadline (time)", value=time(23, 59), key="c_dead_t")
        with d3:
            gd = st.date_input("Grievance end (date)", value=(base + timedelta(days=5)).date(), key="c_griev_d")
            gt = st.time_input("Grievance end (time)", value=time(23, 59), key="c_griev_t")

        instructions = st.text_area("Instructions", max_chars=5000, height=80)
        allow_tavily = st.checkbox(
            "Allow Tavily web search during evaluation",
            value=False,
            help=(
                "Teacher-enabled per exam (spec: conditional Tavily). Off by default; "
                "when on, the evaluator may consult authoritative web sources."
            ),
        )
        submitted = st.form_submit_button("Create draft exam", type="primary")

    if not submitted:
        return

    opens_at = datetime.combine(od, ot)
    deadline_at = datetime.combine(dd, dt_)
    grievance_at = datetime.combine(gd, gt)
    if not (opens_at < deadline_at < grievance_at):
        st.error("Dates must satisfy: opens < deadline < grievance end.")
        return
    if len(title.strip()) < 3:
        st.error("Title must be at least 3 characters.")
        return

    body = {
        "subject_id": subject_ids[subject_idx],
        "class_id": class_ids[class_idx],
        "title": title.strip(),
        "exam_type": exam_type,
        "max_marks": max_marks,
        "instructions": instructions.strip(),
        "opens_at": opens_at.isoformat(),
        "deadline_at": deadline_at.isoformat(),
        "grievance_deadline_at": grievance_at.isoformat(),
        "policy": {"allow_tavily": allow_tavily},
    }
    try:
        exam = client.post("/api/v1/exams", json=body)
    except ApiError as exc:
        show_error(exc, what="exam creation")
        return
    st.session_state["selected_exam_id"] = exam["id"]
    st.session_state["selected_exam_title"] = exam.get("title", "")
    theme.mascot("proud", size=64, caption="Draft created - upload the paper next.")
    st.toast("Draft exam created.")
    if st.button("Open workspace"):
        goto("exam_workspace")


__all__ = ["ALLOWED_UPLOAD_EXTENSIONS", "MAX_UPLOAD_MB", "render"]
