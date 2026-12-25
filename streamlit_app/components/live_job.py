"""Live job panel: SSE stream + polling fallback for one durable job.

Renders the sanitized stage timeline from real backend events, an indeterminate
or numeric progress bar (only when the backend actually sends a percentage), the
stream health note, and a retry action for failed jobs.

The fragment runs at 1 Hz while visible: it consumes thread-fed SSE events when
the live channel is up, and otherwise performs bounded polling of
``GET /jobs/{id}`` (which returns the durable job + missed events). No number is
ever invented - everything shown comes from backend payloads.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from streamlit_app.api import streaming
from streamlit_app.api.client import ApiError
from streamlit_app.api.gateway import get_client
from streamlit_app.components import theme
from streamlit_app.components.helpers import fmt_dt, show_error
from streamlit_app.components.timeline import latest_progress, render_timeline, stage_of
from streamlit_app.state import session as ses

TERMINAL_JOB_STATUSES = {"COMPLETED", "FAILED", "DEAD_LETTER", "CANCELLED"}


def render_live_job(job: dict[str, Any], *, key_prefix: str = "job") -> None:
    """Entry point (page body): start SSE if needed, then render the live panel."""
    job_id = str(job.get("id") or "")
    if not job_id:
        return
    already_final = str(job.get("status") or "").upper() in TERMINAL_JOB_STATUSES
    if streaming.status(job_id) == "idle" and not already_final:
        token = (ses.auth() or {}).get("access_token")
        if token:
            streaming.start_stream(job_id, f"/api/v1/jobs/{job_id}/events", token=token)
    _live_fragment(job_id, job, key_prefix)


def _last_seq(job_id: str) -> int:
    for event in reversed(streaming.events(job_id)):
        try:
            return int(event.get("id"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return 0


def _poll_once(job_id: str) -> dict[str, Any]:
    """Fetch durable job + events after the last seen sequence; fold them in."""
    client = get_client()
    snapshot = client.get(f"/api/v1/jobs/{job_id}", params={"after_seq": _last_seq(job_id)})
    if not isinstance(snapshot, dict):
        return {}
    for event in snapshot.get("events") or []:
        if not isinstance(event, dict):
            continue
        streaming.ingest(
            job_id,
            {
                "id": event.get("seq"),
                "event": "progress",
                "data": event,
                **{k: event[k] for k in ("stage", "status", "progress", "message") if k in event},
            },
            source="poll",
        )
    record = snapshot.get("job") or {}
    if isinstance(record, dict) and record:
        streaming.reconcile_poll(job_id, record)
        if str(record.get("status") or "").upper() in TERMINAL_JOB_STATUSES:
            streaming.mark(job_id, "done")
    return record if isinstance(record, dict) else {}


@st.fragment(run_every=1.0)
def _live_fragment(job_id: str, job: dict[str, Any], key_prefix: str) -> None:
    # ------------------------------------------------------- polling fallback
    if streaming.should_poll(job_id):
        try:
            polled = _poll_once(job_id)
            if polled:
                job = {**job, **polled}
        except ApiError as exc:
            if exc.status_code not in (401, 403):
                st.caption(f"Status refresh failed: {exc.message}")

    events = streaming.events(job_id)
    status = str(job.get("status") or "")
    tone = theme.tone_for(status)
    stage = stage_of(events)
    progress = latest_progress(events)
    stream_live = streaming.status(job_id) == "live"
    active = stream_live and tone in {"running", "retrying"}

    head, tail = st.columns([4, 1])
    with head:
        st.markdown(
            f'<span class="badge {tone}">{status or "UNKNOWN"}</span> '
            f'<span class="meta mono" style="margin-left:8px;">{job.get("type")}</span>',
            unsafe_allow_html=True,
        )
    with tail:
        st.caption(fmt_dt(job.get("updated_at") or job.get("created_at")))

    theme.progress_bar(progress, active=active)
    if progress is not None:
        st.caption(f"Progress reported by backend: **{progress * 100:.0f}%**")
    elif active:
        st.caption("Live - the backend has not reported a numeric percentage yet.")

    note = streaming.stream_note(job_id)
    if note:
        st.caption(f"Live channel: {note}")

    error = job.get("last_error") or {}
    error_message = (
        (str(error.get("message") or "").strip() or "The job failed.") if tone == "failed" else None
    )
    render_timeline(
        job_type=str(job.get("type") or ""),
        current_stage=stage,
        status=status,
        history=events,
        error_message=error_message,
    )

    last_message = next(
        (
            str(event["data"].get("message"))
            for event in reversed(events)
            if isinstance(event.get("data"), dict) and event["data"].get("message")
        ),
        None,
    )
    if last_message:
        st.caption(f"Latest: {last_message}")

    # ------------------------------------------------------------- failures
    # The failing stage itself carries the error inline (see timeline.py); only
    # the attempt counter and the retry action live below the workflow.
    if tone == "failed":
        st.caption(f"Attempts: {job.get('attempts')} / {job.get('max_attempts')}")
        if st.button("Retry job", key=f"{key_prefix}_retry_{job_id}", type="primary"):
            try:
                get_client().post(f"/api/v1/jobs/{job_id}/retry")
                streaming.reset(job_id)
                st.toast("Retry queued.")
                st.rerun()
            except ApiError as exc:
                show_error(exc, what="retry")

    workflow = str((job.get("result_summary") or {}).get("status") or "")
    if workflow in {"awaiting_approval", "awaiting_review"}:
        st.info("Workflow paused: a teacher decision is required (see the Rubrics tab).")


def stop(job_id: str) -> None:
    streaming.reset(job_id)


__all__ = ["render_live_job", "stop"]
