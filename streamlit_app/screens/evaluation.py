"""AI evaluation dashboard: run counts, per-student rows, marks override.

Endpoints: GET /exams, GET /exams/{id}/evaluation-status, GET /exams/{id}/evaluations,
GET /evaluations/{id}, PATCH /evaluations/{id}/marks.

Results are only declared from the Results & grievances screen (explicit confirm);
this screen never publishes anything.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import esc, fmt_dt, show_error
from streamlit_app.components.mascot import mascot, mood_for

COUNTERS = [
    ("runs_pending", "Runs pending"),
    ("runs_running", "Runs running"),
    ("runs_completed", "Runs completed"),
    ("runs_needs_review", "Runs needs review"),
    ("runs_failed", "Runs failed"),
    ("evaluations_auto_graded", "Auto-graded"),
    ("evaluations_needs_review", "Evaluations needs review"),
    ("evaluations_reviewed", "Reviewed"),
]


def _pick_exam(client) -> str | None:
    try:
        payload = client.get("/api/v1/exams")
        exams = payload.get("exams", []) if isinstance(payload, dict) else []
    except ApiError as exc:
        show_error(exc, what="exam list")
        return None
    interesting = [
        e for e in exams
        if e.get("status") in {"CLOSED", "EVALUATING", "REVIEW_PENDING", "RESULTS_DECLARED", "GRIEVANCE_PERIOD"}
    ]
    pool = interesting or exams
    if not pool:
        theme.empty_state("No exams yet.")
        return None
    labels = [f"{e.get('title')} · {e.get('status')}" for e in pool]
    chosen = st.selectbox("Exam", range(len(pool)), format_func=lambda i: labels[i], key="eval_exam")
    return str(pool[chosen]["id"])


def _submissions_monitor(exam_id: str, client) -> None:
    """GET /exams/{id}/submissions: who submitted, which version, original preview.

    Spec §11 ("teacher monitors submissions") and §27 ("original versus OCR
    review"): the teacher opens the byte-for-byte original the student uploaded.
    """
    try:
        payload = client.get(f"/api/v1/exams/{exam_id}/submissions")
    except ApiError as exc:
        show_error(exc, what="submissions")
        return
    rows = payload.get("students") or []
    if not rows:
        st.caption("No enrolled students for this exam.")
        return

    st.dataframe(
        [
            {
                "student": r.get("student_id"),
                "submission": (r.get("submission") or {}).get("status") or "NOT_SUBMITTED",
                "v": (r.get("submission") or {}).get("version") or "-",
                "uploaded": fmt_dt((r.get("submission") or {}).get("uploaded_at")),
                "attendance": r.get("attendance") or "-",
                "evaluation": r.get("evaluation_status") or "-",
                "result": r.get("result_status") or "-",
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )

    submitted = [r for r in rows if (r.get("submission") or {}).get("id")]
    if not submitted:
        st.caption("No submissions yet.")
        return
    labels = [
        f"{r.get('student_id')} · v{(r.get('submission') or {}).get('version')}"
        for r in submitted
    ]
    idx = st.selectbox(
        "Original answer sheet", range(len(submitted)), format_func=lambda i: labels[i],
        key="sub_preview_pick",
    )
    sub_id = str(submitted[idx]["submission"]["id"])
    if st.button("Open original document", key=f"orig_{sub_id}"):
        try:
            data = client.get(f"/api/v1/submissions/{sub_id}/preview")
        except ApiError as exc:
            show_error(exc, what="original preview")
            return
        if isinstance(data, bytes):
            st.download_button(
                "Save original document",
                data=data,
                file_name=f"submission_{sub_id}",
                key=f"dl_orig_{sub_id}",
            )
            st.success(f"Loaded {len(data) // 1024} KB - compare against the extracted answers.")
        else:
            st.error("Unexpected preview payload.")


def render() -> None:
    theme.inject_css()
    theme.page_header(
        "Teacher / Review",
        "AI evaluation",
        "Run health, per-student progress and justified manual mark overrides.",
    )
    client = get_client()
    exam_id = _pick_exam(client)
    if not exam_id:
        return

    try:
        status = client.get(f"/api/v1/exams/{exam_id}/evaluation-status")
    except ApiError as exc:
        show_error(exc, what="evaluation status")
        return

    # ------------------------------------------------------------- headline
    st.caption(
        f"Exam status: `{status.get('exam_status')}` · students {status.get('total_students')} · "
        f"submissions {status.get('submissions_received')} · absent {status.get('absent_recorded')}"
    )
    cols = st.columns(len(COUNTERS))
    for col, (field, label) in zip(cols, COUNTERS, strict=True):
        with col:
            theme.card(f'<div class="meta">{label}</div><h4 class="mono">{status.get(field, 0)}</h4>')

    theme.section_label("Students")
    rows = status.get("students") or []
    if rows:
        st.dataframe(
            [
                {
                    "student": r.get("student_id"),
                    "submission": r.get("submission_status"),
                    "v": r.get("version"),
                    "run": r.get("run_status") or "-",
                    "evaluation": r.get("evaluation_status") or "-",
                    "marks": r.get("total_marks"),
                    "flags": ", ".join(r.get("flags") or []) or "-",
                }
                for r in rows
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        theme.empty_state("No enrolled students for this exam.")

    theme.section_label("Submissions monitor")
    _submissions_monitor(exam_id, client)

    theme.section_label("Evaluations")
    try:
        payload = client.get(f"/api/v1/exams/{exam_id}/evaluations")
        evaluations = payload.get("evaluations") or []
    except ApiError as exc:
        show_error(exc, what="evaluations")
        evaluations = []

    if not evaluations:
        st.caption("No evaluations yet.")
        return

    labels = [
        f"{e.get('student_id')} · {e.get('status')} · "
        f"{e.get('total_marks') if e.get('total_marks') is not None else '-'} marks"
        for e in evaluations
    ]
    idx = st.selectbox("Evaluation", range(len(evaluations)), format_func=lambda i: labels[i])
    evaluation = evaluations[idx]

    # The list payload may omit question scores; fetch the full record.
    try:
        detail = client.get(f"/api/v1/evaluations/{evaluation['id']}")
    except ApiError as exc:
        show_error(exc, what="evaluation detail")
        return

    left, right = st.columns([3, 2])
    with left:
        mood = mood_for(str(detail.get("status") or ""))
        mascot(mood, size=64, caption=str(detail.get("status")))
        st.markdown(
            f"**Total:** {detail.get('total_marks')} / {detail.get('max_marks')} "
            f"({detail.get('percentage')}%) · revision {detail.get('revision')}"
        )
        if detail.get("flags"):
            st.warning("Flags: " + ", ".join(str(f) for f in detail["flags"]))
        if detail.get("overall_feedback"):
            theme.section_label("Overall feedback")
            st.write(detail["overall_feedback"])
        st.caption(
            f"Reviewed by {detail.get('reviewed_by') or '-'} · {fmt_dt(detail.get('reviewed_at'))}"
        )

        theme.section_label("Question scores")
        scores = detail.get("question_scores") or []
        if scores:
            st.dataframe(
                [
                    {k: v for k, v in s.items()} if isinstance(s, dict) else {"value": s}
                    for s in scores
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No per-question scores recorded.")

    with right:
        theme.section_label("Manual mark override")
        st.caption("Every override requires a justification and is audit-logged.")
        q_nos = [str(s.get("q_no")) for s in scores if isinstance(s, dict) and s.get("q_no")]
        if not q_nos:
            st.caption("No questions available to override.")
            return
        with st.form("marks_patch"):
            q_no = st.selectbox("Question", q_nos)
            current = next(
                (s for s in scores if isinstance(s, dict) and str(s.get("q_no")) == q_no), {}
            )
            awarded = st.number_input(
                "Awarded marks",
                min_value=0.0,
                max_value=float(current.get("max_marks") or detail.get("max_marks") or 1000),
                value=float(current.get("awarded_marks") or current.get("marks") or 0.0),
                step=0.25,
            )
            justification = st.text_area("Justification (required)", max_chars=3000, height=80)
            resolve_flag = st.checkbox("Resolve review flags for this question", value=True)
            submitted = st.form_submit_button("Apply override", type="primary")
        if submitted:
            if len(justification.strip()) < 5:
                st.error("Provide a justification (at least 5 characters).")
                return
            body = {
                "q_no": q_no,
                "awarded_marks": awarded,
                "justification": justification.strip(),
                "resolve_flag": resolve_flag,
            }
            try:
                client.patch(f"/api/v1/evaluations/{detail['id']}/marks", json=body)
                st.toast("Marks updated (revision created).")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="mark override")

        st.divider()
        st.caption(f"Evaluation id: `{esc(detail.get('id'))}`")


__all__ = ["render"]
