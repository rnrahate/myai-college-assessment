"""Student exams: paper preview, answer-sheet upload/replace, processing status.

Endpoints: GET /student/exams, GET /exams/{id}/question-paper,
POST /exams/{id}/submissions (first upload), PUT /submissions/{id} (replace),
GET /submissions/{id}/status (live evaluation state).

Only the LATEST valid submission before the deadline counts - the UI states this
explicitly and shows the backend's own version/status fields.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import fmt_dt, show_error
from streamlit_app.components.mascot import mascot
from streamlit_app.config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_MB
from streamlit_app.state import session as ses

PROCESSING_JOB_STATUSES = {"PENDING", "RUNNING", "RETRY"}


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Student / Exams",
        "My exams",
        "Read the paper, upload your answer sheet, and follow evaluation progress.",
    )
    client = get_client()

    try:
        exams = client.get("/api/v1/student/exams") or []
    except Exception as exc:
        show_error(exc, what="exam list")
        return
    if not exams:
        theme.empty_state("No exams are assigned to you yet.")
        return

    labels = [
        f"{e.get('title')} · {e.get('status')}"
        + (" · submitted" if e.get("submission_id") else "")
        for e in exams
    ]
    idx = st.selectbox("Exam", range(len(exams)), format_func=lambda i: labels[i])
    exam = exams[idx]

    status = str(exam.get("status"))
    theme.badge(status, status)
    st.caption(
        f"Opens {fmt_dt(exam.get('opens_at'))} · deadline {fmt_dt(exam.get('deadline_at'))} · "
        f"grievance ends {fmt_dt(exam.get('grievance_deadline_at'))} · max {exam.get('max_marks')} marks"
    )
    if exam.get("instructions"):
        with st.expander("Instructions", expanded=True):
            st.write(exam["instructions"])

    _paper_preview(exam, client)
    st.divider()

    submission_id = exam.get("submission_id")
    if not submission_id:
        _first_upload(exam, client)
        return

    _submission_panel(exam, client)


# ------------------------------------------------------------------ paper
def _paper_preview(exam: dict, client) -> None:
    if not exam.get("has_question_paper"):
        st.info("The question paper is not available for this exam yet.")
        return
    # Backend serves the paper only while the exam is OPEN and before the deadline,
    # so the control is hidden outside that window instead of erroring on click.
    if str(exam.get("status")) != "OPEN":
        st.info(
            f"The question paper opens with the exam on {fmt_dt(exam.get('opens_at'))} "
            f"(status `{exam.get('status')}`)."
        )
        return
    if st.button("Open question paper", key=f"paper_{exam['id']}"):
        try:
            data = client.get(f"/api/v1/exams/{exam['id']}/question-paper")
        except ApiError as exc:
            show_error(exc, what="question paper")
            return
        if isinstance(data, bytes):
            st.download_button(
                "Download question paper",
                data=data,
                file_name=f"question_paper_{exam['id']}",
                key=f"dl_{exam['id']}",
            )
            st.success(f"Loaded ({len(data) // 1024} KB). Use Save to keep a copy.")


# ------------------------------------------------------------------ upload
def _upload_widget(key: str) -> tuple[bytes, str] | None:
    uploaded = st.file_uploader(
        "Answer sheet (photo or PDF)",
        type=[ext.lstrip(".") for ext in ALLOWED_UPLOAD_EXTENSIONS],
        key=key,
        help=f"Accepted: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)} · max {MAX_UPLOAD_MB} MB",
    )
    if uploaded is None:
        return None
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds {MAX_UPLOAD_MB} MB.")
        return None
    return uploaded.getvalue(), str(uploaded.name or "answer_sheet")


def _first_upload(exam: dict, client) -> None:
    st.subheader("Upload your answer sheet")
    if str(exam.get("status")) != "OPEN":
        st.info(
            f"Uploads open when the exam starts on {fmt_dt(exam.get('opens_at'))} "
            f"(status `{exam.get('status')}`)."
        )
        return
    st.caption(
        "Your first upload creates your submission. Before the deadline you may replace it - "
        "only the LATEST valid submission is evaluated."
    )
    upload = _upload_widget(f"first_upload_{exam['id']}")
    if upload is None:
        return
    payload, filename = upload
    if st.button("Submit answer sheet", key=f"submit_{exam['id']}", type="primary"):
        with st.spinner("Uploading and validating..."):
            try:
                client.upload(
                    f"/api/v1/exams/{exam['id']}/submissions",
                    field="file",
                    filename=filename,
                    payload=payload,
                )
            except ApiError as exc:
                show_error(exc, what="submission")
                return
        mascot("celebrate", size=72, caption="Submitted - evaluation will start automatically.")
        ses.set_flash(
            "Answer sheet submitted - evaluation will start automatically.", kind="success"
        )
        st.rerun()


# ------------------------------------------------------------- submission
def _submission_panel(exam: dict, client) -> None:
    submission_id = str(exam.get("submission_id"))
    try:
        state = client.get(f"/api/v1/submissions/{submission_id}/status")
    except ApiError as exc:
        show_error(exc, what="submission status")
        return

    version = state.get("version")
    sub_status = str(state.get("status") or "")
    head, _ = st.columns([6, 1])
    with head:
        st.markdown(f"**Latest valid submission:** version `{version}`")
        theme.badge(sub_status, sub_status)
    st.caption(
        f"Deadline {fmt_dt(state.get('deadline_at'))} · server time {fmt_dt(state.get('server_time'))} "
        f"· evaluation: `{state.get('evaluation_status') or 'not started'}`"
    )
    st.info(
        "Only your **latest valid submission** before the deadline is evaluated. "
        "Replacing it creates a new version and supersedes the previous one."
    )

    # ------------------------------------------------------- original document
    # Spec §12: the student can always re-open the exact file they uploaded.
    if st.button("Preview my original answer sheet", key=f"orig_prev_{submission_id}"):
        try:
            data = client.get(f"/api/v1/submissions/{submission_id}/preview")
        except ApiError as exc:
            show_error(exc, what="original preview")
        else:
            if isinstance(data, bytes):
                st.download_button(
                    "Save my original answer sheet",
                    data=data,
                    file_name=f"my_submission_{submission_id}",
                    key=f"dl_mine_{submission_id}",
                )
                st.success(f"Loaded your original upload ({len(data) // 1024} KB).")
            else:
                st.error("Unexpected preview payload.")

    # ------------------------------------------------------ replace (before deadline)
    if state.get("can_replace"):
        with st.expander("Replace my answer sheet (before deadline)"):
            upload = _upload_widget(f"replace_{submission_id}")
            if upload and st.button("Replace submission", key=f"replace_btn_{submission_id}"):
                payload, filename = upload
                with st.spinner("Uploading..."):
                    try:
                        client.upload(
                            f"/api/v1/submissions/{submission_id}",
                            field="file",
                            filename=filename,
                            payload=payload,
                            method="PUT",
                        )
                    except ApiError as exc:
                        show_error(exc, what="replacement")
                        return
                st.toast("Replaced - the new version is now your valid submission.")
                st.rerun()
    elif str(state.get("deadline_at") or "") and not state.get("can_replace"):
        st.caption("Replacement is no longer available (deadline passed or submission frozen).")

    # ------------------------------------------------------- live evaluation
    _status_fragment(submission_id, state)


@st.fragment(run_every=5.0)
def _status_fragment(submission_id: str, state: dict) -> None:
    """Poll submission status while evaluation runs; render cached state once final."""
    job_status = str(state.get("job_status") or "")
    eval_status = str(state.get("evaluation_status") or "")
    final = (
        job_status.upper() in {"COMPLETED", "FAILED", "DEAD_LETTER", "CANCELLED"}
        or eval_status.upper() in {"AUTO_GRADED", "NEEDS_REVIEW", "REVIEWED", "DECLARED"}
        or state.get("result_declared")
    )
    if not final:
        try:
            fresh = get_client().get(f"/api/v1/submissions/{submission_id}/status")
            if isinstance(fresh, dict):
                state = {**state, **fresh}
        except ApiError:
            pass

    job_status = str(state.get("job_status") or "")
    eval_status = str(state.get("evaluation_status") or "")
    tone = theme.tone_for(eval_status or job_status)

    theme.section_label("Evaluation progress")
    st.markdown(
        f'<span class="badge {tone}">{esc_status(eval_status or job_status or "QUEUED")}</span>'
        f'<span class="meta" style="margin-left:8px;">run: {esc_status(job_status or "-")}</span>',
        unsafe_allow_html=True,
    )
    if state.get("result_declared"):
        st.success("Your result has been declared - see Results & feedback.")
        return
    if str(eval_status).upper() == "NEEDS_REVIEW":
        st.info("Your submission is queued for teacher review.")
        return
    if str(job_status).upper() == "FAILED":
        st.error("Evaluation hit a problem. Your teacher has been notified.")
        return
    if str(eval_status).upper() in {"AUTO_GRADED", "REVIEWED"} or str(job_status).upper() == "COMPLETED":
        st.success("Evaluation complete. Waiting for result declaration.")
        return
    st.caption("Evaluation is running - this panel refreshes automatically.")


def esc_status(value: str) -> str:
    return str(value).replace("_", " ").title()


__all__ = ["render"]
