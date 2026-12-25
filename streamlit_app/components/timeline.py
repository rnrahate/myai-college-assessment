"""Graphical workflow: renders a job's REAL sanitized stages as a route map.

The component never invents progress - a stage is marked "active" only when the
backend's latest event names it, and the route freezes at the last known stage
when the stream drops (the polling fallback then reconciles).

Node states drive the visuals:
- ``done``     green check - the route has travelled through this stage;
- ``active``   highlighted card + spinning node - where processing is NOW;
- ``failed``   red node with the backend's error message inline, so the exact
               failing stage is unmissable;
- ``pending``  dimmed - not reached yet while the job is still live;
- ``skipped``  dashed - a terminal run never took this branch (e.g. the OCR
               fallback when the primary OCR succeeded): the exact route taken.

Status tone normalisation matches ``theme.tone_for`` (durable job records are
UPPERCASE, progress events lowercase) so ``FAILED``/``COMPLETED`` records colour
correctly.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from streamlit_app.components.helpers import esc
from streamlit_app.config import DOCUMENT_STAGES, EVALUATION_STAGES, STATUS_TONE

# Terminal statuses: no further stages will arrive (durable records are uppercase).
TERMINAL_STATUSES = {
    "completed",
    "completed_with_warnings",
    "failed",
    "dead_letter",
    "cancelled",
    "COMPLETED",
    "COMPLETED_WITH_WARNINGS",
    "FAILED",
    "DEAD_LETTER",
    "CANCELLED",
}

_NODE_GLYPH = {"done": "\u2713", "active": "\u21bb", "failed": "\u2715", "pending": "\u00b7", "skipped": "\u2013"}
# States that get a pill in the card header (done/pending read from the node glyph).
_CHIP = {
    "active": ("running", "running"),
    "failed": ("failed", "failed"),
}


def stages_for(job_type: str | None) -> list[tuple[str, str]]:
    if job_type in {"teacher_preparation", "prepare", "document"}:
        return DOCUMENT_STAGES
    return EVALUATION_STAGES


def tone_of(status: str | None) -> str:
    """Case-insensitive status -> badge semantic (mirrors theme.tone_for)."""
    value = str(status or "")
    return STATUS_TONE.get(value, STATUS_TONE.get(value.upper(), STATUS_TONE.get(value.lower(), "pending")))


def build_flow_html(
    *,
    job_type: str | None,
    current_stage: str | None,
    status: str | None,
    history: list[dict[str, Any]] | None = None,
    error_message: str | None = None,
) -> str:
    """Build the workflow HTML from REAL backend events (pure, unit-testable)."""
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
    tone = tone_of(status)
    failed = tone == "failed"
    terminal = str(status or "") in TERMINAL_STATUSES

    steps: list[str] = []
    failed_shown = False
    total = len(ordered)
    for idx, (stage, label) in enumerate(ordered):
        if stage in reached:
            is_last = stage == last_seen
            if failed and is_last:
                state = "failed"
                failed_shown = True
            elif is_last and not terminal:
                state = "active"
            else:
                state = "done"
        else:
            # A terminal run never advances again: unreached stages document the
            # branch the route did NOT take (e.g. OCR fallback not needed).
            state = "skipped" if terminal else "pending"

        is_last_row = idx == total - 1
        rail = f'<div class="flow-rail"><span class="flow-node">{_NODE_GLYPH[state]}</span>'
        if not is_last_row:
            rail += '<span class="flow-link"></span>'
        rail += "</div>"

        head = [f'<span class="flow-label">{esc(label)}</span>']
        if state == "skipped":
            text = "not reached" if failed else "skipped"
            head.append(f'<span class="badge pending">{text}</span>')
        elif state in _CHIP:
            cls, text = _CHIP[state]
            head.append(f'<span class="badge {cls}">{text}</span>')

        note = ""
        if state == "active":
            note = f'<div class="flow-note">stage {idx + 1} of {total} &middot; in progress</div>'
        error_box = ""
        if state == "failed" and error_message:
            error_box = f'<div class="flow-error">{esc(error_message)}</div>'

        steps.append(
            f'<div class="flow-step {state}">{rail}'
            f'<div class="flow-card"><div class="flow-head">{"".join(head)}</div>'
            f"{note}{error_box}</div></div>"
        )

    # A job that failed before announcing any stage still must show its error.
    banner = ""
    if failed and not failed_shown and error_message:
        banner = f'<div class="flow-banner">{esc(error_message)}</div>'

    return f'<div class="flow">{banner}{"".join(steps)}</div>'


def render_timeline(
    *,
    job_type: str | None,
    current_stage: str | None,
    status: str | None,
    history: list[dict[str, Any]] | None = None,
    error_message: str | None = None,
) -> None:
    """Render the pipeline as an ordered workflow driven by backend stage names.

    Parameters mirror what the SSE reader has observed (``history`` = sanitized
    events already received for this job); ``error_message`` is the backend's
    ``last_error`` for failed jobs and is shown on the failing stage.
    """
    st.markdown(
        build_flow_html(
            job_type=job_type,
            current_stage=current_stage,
            status=status,
            history=history,
            error_message=error_message,
        ),
        unsafe_allow_html=True,
    )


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


__all__ = [
    "TERMINAL_STATUSES",
    "build_flow_html",
    "latest_progress",
    "parse_event_data",
    "render_timeline",
    "stage_of",
    "stages_for",
    "tone_of",
]
