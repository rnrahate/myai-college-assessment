"""Exam workspace: details, documents, processing, questions and rubrics tabs.

Selected exam lives in ``st.session_state['selected_exam_id']`` (set from Exam
management). Every action maps to a real backend endpoint; state transitions the
backend does not expose (open/close are scheduler-driven) are never shown as
buttons.
"""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import live_job, theme
from streamlit_app.components.helpers import esc, fmt_dt, goto, show_error
from streamlit_app.config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_MB
from streamlit_app.state import session as ses

EXAM_EDITABLE = {"title", "exam_type", "instructions", "opens_at", "deadline_at", "grievance_deadline_at"}

_TAB_CACHE_KEY = "ws_tab_cache"
_TAB_TTL_SECONDS = 8.0


def _tab_get(client, path: str, *, ttl: float = _TAB_TTL_SECONDS):
    """Session-scoped TTL cache for read-only workspace GETs.

    Every widget interaction reruns the script; without this each rerun refires
    the exam/jobs/questions/rubrics/audit GETs (the request storm visible in the
    API log). Keys include the user id so a logout/login in the same browser
    session never serves another user's data. Mutating actions call
    :func:`_tab_cache_clear` so fresh state shows immediately.
    """
    cache: dict = st.session_state.setdefault(_TAB_CACHE_KEY, {})
    key = f"{ses.user_id() or '?'}|{path}"
    now = time.monotonic()
    hit = cache.get(key)
    if hit is not None and now - hit[0] < ttl:
        return hit[1]
    data = client.get(path)
    cache[key] = (now, data)
    return data


def _tab_cache_clear() -> None:
    st.session_state.pop(_TAB_CACHE_KEY, None)


def _dt_parts(value: str | None) -> tuple[date, dtime]:
    """Split an ISO timestamp into (date, time) for the schedule form.

    Aware timestamps are normalised to UTC and stripped (the console's create
    form also submits naive UTC ISO strings). Falls back to tomorrow 09:00.
    """
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(UTC).replace(tzinfo=None)
        return parsed.date(), parsed.time()
    except (TypeError, ValueError):
        base = datetime.now(UTC).replace(tzinfo=None) + timedelta(days=1)
        return base.date(), dtime(9, 0)


def render() -> None:
    theme.inject_css()
    exam_id = st.session_state.get("selected_exam_id")
    if not exam_id:
        theme.page_header("Teacher / Workspace", "Exam workspace")
        theme.empty_state("Pick an exam from Exam management first.")
        if st.button("Go to Exam management"):
            goto("teacher_exams")
        return

    client = get_client()
    try:
        exam = _tab_get(client, f"/api/v1/exams/{exam_id}")
    except Exception as exc:
        show_error(exc, what="exam")
        return

    title = str(exam.get("title") or "")
    theme.page_header(
        "Teacher / Workspace",
        title,
        f"`{exam.get('id')}` · {exam.get('exam_type')} · created {fmt_dt(exam.get('created_at'))}",
    )
    status = str(exam.get("status"))
    c1, c2 = st.columns([4, 1])
    with c1:
        theme.badge(status, status)
        st.caption(
            f"Opens {fmt_dt(exam.get('opens_at'))} → deadline {fmt_dt(exam.get('deadline_at'))} "
            f"→ grievance ends {fmt_dt(exam.get('grievance_deadline_at'))}"
        )
        if status in {"DRAFT", "PREPARING"}:
            st.caption(
                "🔒 **Not visible to students yet** — the exam appears in the student portal once it "
                "reaches `READY` (upload both documents → preparation → approve rubric); the paper "
                "itself becomes downloadable once the scheduler opens it."
            )
    with c2:
        if st.button("← All exams"):
            goto("teacher_exams")

    warnings = exam.get("validation_warnings") or []
    if warnings:
        st.warning(" · ".join(str(w) for w in warnings))

    tab_details, tab_docs, tab_jobs, tab_questions, tab_rubrics = st.tabs(
        ["Details", "Documents", "Processing", "Questions", "Rubrics"]
    )
    with tab_details:
        _details_tab(exam, client)
    with tab_docs:
        _documents_tab(exam, client)
    with tab_jobs:
        _processing_tab(exam, client)
    with tab_questions:
        _questions_tab(exam, client)
    with tab_rubrics:
        _rubrics_tab(exam, client)


# --------------------------------------------------------------------- details
def _details_tab(exam: dict, client) -> None:
    left, right = st.columns(2)
    with left:
        theme.section_label("Metadata")
        st.markdown(
            f"- **Subject / class:** `{exam.get('subject_id')}` / `{exam.get('class_id')}`\n"
            f"- **Max marks:** {exam.get('max_marks')}\n"
            f"- **Policy rounding:** {(exam.get('policy') or {}).get('rounding', '-')}\n"
            f"- **Passing %:** {(exam.get('policy') or {}).get('passing_percentage') or '-'}\n"
            f"- **Tavily allowed:** {exam.get('tavily_enabled')}\n"
            f"- **Versions:** questions v{exam.get('questions_version')} · "
            f"rubric v{exam.get('rubric_version')} · knowledge v{exam.get('knowledge_version')}"
        )
        if exam.get("instructions"):
            theme.section_label("Instructions")
            st.write(exam["instructions"])
        st.caption(
            "Opening/closing happens automatically on the backend schedule "
            "(open_due_exams / close_overdue_exams scheduler jobs)."
        )
    with right:
        theme.section_label("Edit (before opening)")
        if str(exam.get("status")) != "DRAFT":
            st.caption("Metadata edits are only allowed while the exam is DRAFT.")
        else:
            _edit_form(exam, client)

    _lifecycle_section(exam, client)


def _edit_form(exam: dict, client) -> None:
    with st.form(f"edit_{exam['id']}"):
        title = st.text_input("Title", value=exam.get("title", ""), max_chars=200)
        exam_type = st.text_input("Type", value=exam.get("exam_type", ""), max_chars=40)
        instructions = st.text_area(
            "Instructions", value=exam.get("instructions", ""), max_chars=5000, height=100
        )
        st.caption("Schedule - the backend opens/closes the exam automatically on these times.")
        open_parts = _dt_parts(exam.get("opens_at"))
        dead_parts = _dt_parts(exam.get("deadline_at"))
        griev_parts = _dt_parts(exam.get("grievance_deadline_at"))
        s1, s2, s3 = st.columns(3)
        with s1:
            opens_date = st.date_input("Opens (date)", value=open_parts[0], key="e_open_d")
            opens_time = st.time_input("Opens (time)", value=open_parts[1], key="e_open_t")
        with s2:
            dead_date = st.date_input("Deadline (date)", value=dead_parts[0], key="e_dead_d")
            dead_time = st.time_input("Deadline (time)", value=dead_parts[1], key="e_dead_t")
        with s3:
            griev_date = st.date_input("Grievance end (date)", value=griev_parts[0], key="e_griev_d")
            griev_time = st.time_input("Grievance end (time)", value=griev_parts[1], key="e_griev_t")
        tavily_on = st.checkbox(
            "Allow Tavily web search during evaluation",
            value=bool(exam.get("tavily_enabled")),
            key="e_tavily",
            help="Teacher-enabled per exam; off by default (conditional Tavily).",
        )
        saved = st.form_submit_button("Save changes", type="primary")
    if saved:
        body = {"title": title.strip(), "exam_type": exam_type.strip(), "instructions": instructions}
        opens_at = datetime.combine(opens_date, opens_time)
        deadline_at = datetime.combine(dead_date, dead_time)
        grievance_at = datetime.combine(griev_date, griev_time)
        if not opens_at < deadline_at < grievance_at:
            st.error("Dates must satisfy opens < deadline < grievance end.")
            return
        body.update(
            {
                "opens_at": opens_at.isoformat(),
                "deadline_at": deadline_at.isoformat(),
                "grievance_deadline_at": grievance_at.isoformat(),
                "tavily_enabled": tavily_on,
            }
        )
        try:
            client.patch(f"/api/v1/exams/{exam['id']}", json=body)
            _tab_cache_clear()
            ses.set_flash("Details and schedule saved.", kind="success")
            st.rerun()
        except ApiError as exc:
            show_error(exc, what="save")


def _lifecycle_section(exam: dict, client) -> None:
    """Archive after the grievance window (spec §24) + immutable audit trail (§11)."""
    exam_id = exam["id"]
    status = str(exam.get("status"))
    theme.section_label("Lifecycle & audit")
    if status == "GRIEVANCE_PERIOD":
        with st.expander("Archive exam (after the grievance window)"):
            st.caption(
                "Archiving purges raw files, knowledge chunks and checkpoints while "
                "retaining results and audit history. Requires no open grievances."
            )
            notes = st.text_area(
                "Archive notes (optional)", max_chars=2000, height=80, key="arch_notes"
            )
            confirm = st.checkbox(
                "I confirm this exam is final and its grievance window has closed"
            )
            if st.button("Archive exam", type="primary", disabled=not confirm, key="arch_btn"):
                try:
                    client.post(
                        f"/api/v1/exams/{exam_id}/archive",
                        json={"confirm": True, "notes": notes.strip()},
                    )
                    _tab_cache_clear()
                    ses.set_flash("Exam archived - results and audit history retained.", kind="success")
                    st.rerun()
                except ApiError as exc:
                    show_error(exc, what="archive")
    else:
        st.caption(f"Archiving becomes available in `GRIEVANCE_PERIOD` (current: `{status}`).")

    with st.expander("Audit trail (immutable)"):
        try:
            logs = _tab_get(client, f"/api/v1/exams/{exam_id}/audit-logs")
        except ApiError as exc:
            show_error(exc, what="audit logs")
            logs = []
        if not logs:
            st.caption("No audit records yet.")
        for entry in logs:
            st.markdown(
                f"- `{fmt_dt(entry.get('timestamp'))}` · **{esc(entry.get('action') or '')}** · "
                f"{esc(entry.get('actor_role') or '-')} `{esc(entry.get('actor_id') or '')}`"
            )


# ------------------------------------------------------------------- documents
def _documents_tab(exam: dict, client) -> None:
    exam_id = exam["id"]
    status = str(exam.get("status"))
    theme.section_label("Question paper")
    _upload_block(exam, client, kind="question_paper", endpoint=f"/api/v1/exams/{exam_id}/question-paper", editable=status == "DRAFT")
    theme.section_label("Answer key (confidential - never shown to students)")
    _upload_block(exam, client, kind="answer_key", endpoint=f"/api/v1/exams/{exam_id}/answer-key", editable=status == "DRAFT")

    theme.section_label("Preview original document")
    if st.button("Download question paper", key="preview_paper", disabled=not exam.get("question_paper_file_id")):
        try:
            data = client.get(f"/api/v1/exams/{exam_id}/question-paper")
            if isinstance(data, bytes):
                st.download_button(
                    "Save question paper",
                    data=data,
                    file_name=f"question_paper_{exam_id}",
                    key="dl_paper",
                )
                st.success(f"Fetched {len(data) // 1024} KB.")
            else:
                st.error("Unexpected preview payload.")
        except ApiError as exc:
            show_error(exc, what="preview")
    st.caption(
        f"Question paper file: `{exam.get('question_paper_file_id') or 'none'}` · "
        f"answer key file: `{exam.get('answer_key_file_id') or 'none'}`"
    )


def _upload_block(exam: dict, client, *, kind: str, endpoint: str, editable: bool) -> None:
    file_id = exam.get(f"{kind}_file_id")
    st.caption(
        f"Current: {'uploaded (' + str(file_id) + ')' if file_id else 'none'} · "
        f"accepted: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)} · max {MAX_UPLOAD_MB} MB"
    )
    if not editable:
        st.caption("Uploads are only allowed while the exam is DRAFT.")
        return
    uploaded = st.file_uploader(
        f"Upload {kind.replace('_', ' ')}",
        type=[ext.lstrip(".") for ext in ALLOWED_UPLOAD_EXTENSIONS],
        key=f"up_{kind}_{exam['id']}",
    )
    if uploaded is None:
        return
    size = uploaded.size
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds {MAX_UPLOAD_MB} MB.")
        return
    if st.button(f"Upload {kind.replace('_', ' ')}", key=f"up_btn_{kind}_{exam['id']}", type="primary"):
        with st.spinner("Uploading and validating..."):
            try:
                client.upload(
                    endpoint,
                    field="file",
                    filename=uploaded.name,
                    payload=uploaded.getvalue(),
                )
            except ApiError as exc:
                show_error(exc, what="upload")
                return
        _tab_cache_clear()
        st.toast("Uploaded.")
        st.rerun()


# ------------------------------------------------------------------ processing
def _processing_tab(exam: dict, client) -> None:
    exam_id = exam["id"]
    status = str(exam.get("status"))

    if status == "DRAFT" and exam.get("question_paper_document_id"):
        st.info("Question paper uploaded. Start AI preparation to extract questions and build the rubric.")
    if status == "DRAFT" and st.button(
        "Start AI preparation",
        key="start_prep",
        type="primary",
        disabled=not exam.get("question_paper_document_id"),
    ):
        try:
            payload = client.post(f"/api/v1/exams/{exam_id}/prepare")
            job = payload.get("job") or {}
            if job.get("id"):
                from streamlit_app.api import streaming

                streaming.reset(str(job["id"]))
            _tab_cache_clear()
            st.toast("Preparation started.")
            st.rerun()
        except ApiError as exc:
            show_error(exc, what="preparation")

    try:
        jobs = _tab_get(client, f"/api/v1/exams/{exam_id}/jobs")
    except ApiError as exc:
        show_error(exc, what="job list")
        jobs = []
    if not jobs:
        theme.empty_state("No processing jobs yet for this exam.")
        return

    jobs = sorted(jobs, key=lambda j: str(j.get("created_at") or ""), reverse=True)
    labels = [
        f"{j.get('type')} · {j.get('status')} · {fmt_dt(j.get('created_at'))}" for j in jobs
    ]
    chosen = st.selectbox("Job", range(len(jobs)), format_func=lambda i: labels[i], key="job_pick")
    live_job.render_live_job(jobs[chosen], key_prefix="ws")


# ------------------------------------------------------------------- questions
def _questions_tab(exam: dict, client) -> None:
    try:
        payload = _tab_get(client, f"/api/v1/exams/{exam['id']}/questions")
    except ApiError as exc:
        show_error(exc, what="questions")
        return
    questions = payload.get("questions") or []
    st.caption(
        f"Version {payload.get('version')} · {len(questions)} questions · "
        f"warnings: {', '.join(payload.get('validation_warnings') or []) or 'none'}"
    )
    if not questions:
        theme.empty_state("No questions extracted yet - run Processing first.")
        return

    rows = [
        {
            "q_no": q.get("q_no"),
            "type": q.get("question_type"),
            "max_marks": q.get("max_marks"),
            "optional": q.get("optional"),
            "text": (q.get("text") or "")[:120],
        }
        for q in questions
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    with st.expander("Correct a question (creates a new version)"):
        with st.form("correct_question"):
            q_no = st.selectbox("Question", [q["q_no"] for q in questions])
            current = next(q for q in questions if q["q_no"] == q_no)
            text = st.text_area("Text", value=current.get("text", ""), max_chars=10000, height=120)
            max_marks = st.number_input(
                "Max marks", min_value=0.0, max_value=1000.0, value=float(current.get("max_marks") or 0)
            )
            answer = st.text_area(
                "Official answer", value=current.get("answer_text") or "", max_chars=10000, height=80
            )
            saved = st.form_submit_button("Save correction", type="primary")
        if saved:
            body = {
                "questions": [
                    {
                        "q_no": q_no,
                        "text": text,
                        "max_marks": max_marks,
                        "answer_text": answer or None,
                    }
                ]
            }
            try:
                client.post(f"/api/v1/exams/{exam['id']}/questions/correct", json=body)
                _tab_cache_clear()
                st.toast("Question updated - new version created.")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="question correction")


# --------------------------------------------------------------------- rubrics
def _rubrics_tab(exam: dict, client) -> None:
    try:
        payload = _tab_get(client, f"/api/v1/exams/{exam['id']}/rubrics")
    except ApiError as exc:
        show_error(exc, what="rubrics")
        return
    rubrics = payload.get("rubrics") or []
    if not rubrics:
        theme.empty_state("No rubric versions yet - run Processing first.")
        return

    rubrics = sorted(rubrics, key=lambda r: int(r.get("version") or 0), reverse=True)
    labels = [
        f"v{r.get('version')} · {r.get('status')} · {len(r.get('questions') or [])} questions"
        for r in rubrics
    ]
    idx = st.selectbox("Rubric version", range(len(rubrics)), format_func=lambda i: labels[i])
    rubric = rubrics[idx]

    cols = st.columns([3, 1, 1])
    with cols[0]:
        st.caption(
            f"Total marks: {rubric.get('total_marks')} · approved by "
            f"{rubric.get('approved_by') or '-'} at {fmt_dt(rubric.get('approved_at'))}"
        )
    with cols[1]:
        if st.button("Reload", key="rubric_reload"):
            st.rerun()
    with cols[2]:
        can_approve = str(rubric.get("status", "")).lower() in {"proposed", "pending", "draft"}
        if st.button(
            "Approve rubric", key="rubric_approve", type="primary", disabled=not can_approve
        ):
            try:
                client.post(
                    f"/api/v1/rubrics/{rubric['id']}/approve", json={"notes": "Approved from console."}
                )
                _tab_cache_clear()
                st.toast("Rubric approved.")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="rubric approval")

    if rubric.get("validation_warnings"):
        st.warning(" · ".join(str(w) for w in rubric["validation_warnings"]))

    for q in rubric.get("questions") or []:
        with st.expander(f"{q.get('q_no')} · {q.get('max_marks')} marks · {q.get('question_type')}"):
            st.write(q.get("text") or q.get("reference_answer") or "")
            for criterion in q.get("criteria") or []:
                st.markdown(
                    f"- **{esc(criterion.get('description'))}** "
                    f"(max {criterion.get('max_marks')}): "
                    + ", ".join(
                        f"{esc(lv.get('label'))} ({lv.get('awarded_fraction')})"
                        for lv in criterion.get("levels") or []
                    )
                )

    with st.expander("Rubric notes"):
        notes = st.text_area(
            "Notes", value=rubric.get("notes") or "", max_chars=2000, key="rubric_notes"
        )
        if st.button("Save notes", key="save_notes"):
            try:
                client.patch(f"/api/v1/rubrics/{rubric['id']}", json={"notes": notes})
                _tab_cache_clear()
                st.toast("Notes saved.")
            except ApiError as exc:
                show_error(exc, what="notes")


def _current_user() -> dict:
    return ses.user()


__all__ = ["render"]
