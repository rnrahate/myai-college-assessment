"""Stage timeline: renders a job's REAL sanitized stages from SSE / job status.

The component never invents progress - it marks a stage "active" only when the
backend's latest event names it, and freezes at the last known stage when the
stream drops (polling fallback then reconciles).
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from streamlit_app.config import DOCUMENT_STAGES, EVALUATION_STAGES, STATUS_TONE

# Terminal statuses: no further stages will arrive.
TERMINAL_STATUSES = {"completed", "completed_with_warnings", "failed", "dead_letter"}


def stages_for(job_type: str | None) -> list[tuple[str, str]]:
    if job_type in {"teacher_preparation", "prepare", "document"}:
        return DOCUMENT_STAGES
    return EVALUATION_STAGES


def render_timeline(
    *,
    job_type: str | None,
    current_stage: str | None,
    status: str | None,
    history: list[dict[str, Any]] | None = None,
) -> None:
    """Render the pipeline as an ordered list driven by backend stage names.

    Parameters mirror what the SSE reader has observed (``history`` = sanitized
    events already received for this job).
    """
    ordered = stages_for(job_type)
    known = {stage for stage, _ in ordered}
    # Stage index: the furthest stage the backend has actually announced.
    seen_order: list[str] = []
    for event in history or []:
        stage = str(event.get("stage") or "")
        if stage in known and stage not in seen_order:
            seen_order.append(stage)
    if current_stage in known and current_stage not in seen_order:
        seen_order.append(current_stage)
    reached = set(seen_order)
    last_seen = seen_order[-1] if seen_order else None
    tone = STATUS_TONE.get(str(status or ""), "pending")
    failed = tone == "failed"

    items: list[str] = []
    for stage, label in ordered:
        if stage in reached:
            is_last = stage == last_seen
            if failed and is_last:
                cls = "failed"
            elif is_last and status not in TERMINAL_STATUSES:
                cls = "active"
            else:
                cls = "done"
        else:
            cls = ""
        items.append(f'<li class="{cls}">{label}</li>')
    st.markdown('<ul class="timeline">' + "".join(items) + "</ul>", unsafe_allow_html=True)


def parse_event_data(raw: str) -> dict[str, Any]:
    """Parse an SSE ``data`` payload defensively (backend-sanitized JSON)."""
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def latest_progress(events: list[dict[str, Any]]) -> float | None:
    """Latest numeric progress (0..1) if the backend sent one, else None.

    None means "no percentage available" - the UI shows an indeterminate live
    bar instead of a made-up number.
    """
    for event in reversed(events):
        value = event.get("progress")
        if isinstance(value, int | float):
            return max(0.0, min(1.0, float(value) / 100.0 if value > 1 else float(value)))
    return None


def stage_of(events: list[dict[str, Any]]) -> str | None:
    for event in reversed(events):
        stage = event.get("stage")
        if stage:
            return str(stage)
    return None
