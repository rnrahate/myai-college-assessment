"""Live workflow visualization: SSE reader thread + polling fallback.

Contract
--------
* Events come ONLY from the backend's sanitized SSE stream (``GET /jobs/{id}/sse``)
  or from polling ``GET /jobs/{id}``. Percentages/stages are never fabricated;
  when no numeric progress exists the UI shows an indeterminate live bar.
* The reader runs in a daemon thread writing into a plain dict (created on the
  main thread) so Streamlit session state is never touched off-thread.
* ``Last-Event-ID`` is replayed on reconnect so no event is lost; if the stream
  errors out, the page falls back to bounded polling and reconciles state.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import httpx

from streamlit_app import config

STREAMS_KEY = "myai_streams"

# Poll cadence while the SSE stream is unavailable (seconds).
POLL_INTERVAL = 2.0

StreamStore = dict[str, Any]


def store() -> StreamStore:
    """Main-thread access to the per-job stream registry (in session_state)."""
    import streamlit as st

    return st.session_state.setdefault(STREAMS_KEY, {})


def state_for(job_id: str) -> dict[str, Any]:
    """Return (creating if needed) the mutable state dict for one job stream."""
    return store().setdefault(
        job_id,
        {
            "events": [],  # sanitized event dicts, append-only
            "status": "idle",  # idle | live | done | error
            "last_id": None,  # last SSE id seen (for Last-Event-ID resume)
            "error": None,
            "lock": threading.Lock(),
        },
    )


def ingest(job_id: str, event: dict[str, Any], *, source: str = "sse") -> bool:
    """Append one event (dedupe by SSE id). Returns True when newly added."""
    state = state_for(job_id)
    with state["lock"]:
        event_id = event.get("id")
        if event_id is not None:
            if any(e.get("id") == event_id for e in state["events"]):
                return False
            state["last_id"] = str(event_id)
        event = dict(event)
        event["source"] = source
        state["events"].append(event)
        return True


def mark(job_id: str, status: str, *, error: str | None = None) -> None:
    state = state_for(job_id)
    with state["lock"]:
        state["status"] = status
        if error is not None:
            state["error"] = error


def events(job_id: str) -> list[dict[str, Any]]:
    return list(state_for(job_id)["events"])


def status(job_id: str) -> str:
    return str(state_for(job_id)["status"])


def reset(job_id: str) -> None:
    store().pop(job_id, None)


# --------------------------------------------------------------------- SSE
def start_stream(job_id: str, path: str, *, token: str | None) -> bool:
    """Start a background SSE reader for ``path`` (idempotent per job).

    Returns True when a new reader thread was started.
    """
    state = state_for(job_id)
    if state["status"] in {"live"} or state.get("running"):
        return False
    state["running"] = True
    thread = threading.Thread(
        target=_read_stream,
        args=(job_id, path, token, state),
        name=f"myai-sse-{job_id[:8]}",
        daemon=True,
    )
    state["thread"] = thread
    thread.start()
    return True


def _read_stream(job_id: str, path: str, token: str | None, state: dict[str, Any]) -> None:
    """Daemon worker: consume SSE until terminal event, error or timeout."""
    from streamlit_app.api.client import _iter_sse

    headers = {"User-Agent": "MyAI-College-Client/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_id = state.get("last_id")
    if last_id:
        headers["Last-Event-ID"] = str(last_id)
    try:
        mark(job_id, "live")
        with httpx.Client(
            base_url=config.API_BASE_URL,
            timeout=config.SSE_READ_TIMEOUT,
            follow_redirects=False,
            headers=headers,
        ) as client, client.stream("GET", path) as response:
            if response.status_code >= 400:
                response.read()
                mark(job_id, "error", error=f"Stream refused ({response.status_code}).")
                return
            terminal = False
            for payload in _iter_sse(response):
                data = _safe_json(payload.get("data", ""))
                event = {
                    "id": payload.get("id"),
                    "event": payload.get("event", "message"),
                    "data": data,
                }
                # Flatten common backend fields for the timeline renderer.
                for field in ("stage", "status", "progress", "message", "job_id", "exam_id"):
                    if field in data:
                        event[field] = data[field]
                ingest(job_id, event, source="sse")
                if payload.get("event") == "error":
                    message = str(data.get("message") or "Progress stream interrupted.")
                    mark(job_id, "error", error=message)
                    return
                if _is_terminal(event):
                    terminal = True
                    break
            mark(job_id, "done" if terminal else "error",
                 error=None if terminal else "Stream ended without a terminal event.")
    except httpx.TimeoutException:
        # Heartbeat idle timeout: the page keeps polling and reconciles.
        mark(job_id, "error", error="Live channel idle.")
    except httpx.HTTPError as exc:
        mark(job_id, "error", error=f"Live channel lost ({exc.__class__.__name__}).")
    finally:
        state["running"] = False


def _is_terminal(event: dict[str, Any]) -> bool:
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    status = str(data.get("status") or event.get("status") or "").lower()
    name = str(event.get("event") or "").lower()
    if name == "done":
        return True
    return status in {"completed", "completed_with_warnings", "failed", "dead_letter", "cancelled"}


def _safe_json(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# ------------------------------------------------------------------ polling
def reconcile_poll(job_id: str, job: dict[str, Any]) -> bool:
    """Fold one polled job record into the event log (fallback path).

    Polling never invents detail the API does not return: it synthesises a single
    ``source="poll"`` event carrying the job's real ``status``/``stage``/
    ``progress`` and only appends when something actually changed.
    """
    if not isinstance(job, dict):
        return False
    current = events(job_id)
    last = current[-1] if current else None
    snapshot = {
        "status": job.get("status"),
        "stage": job.get("stage"),
        "progress": job.get("progress"),
        "message": job.get("message"),
    }
    if last and all(last.get(k) == v for k, v in snapshot.items()):
        return False
    event = {"id": f"poll-{len(current)}", "event": "progress", **snapshot}
    return ingest(job_id, event, source="poll")


def should_poll(job_id: str) -> bool:
    """True when the live stream is unavailable and the job is not finalised."""
    return status(job_id) not in {"live", "done"}


def stream_note(job_id: str) -> str | None:
    """Human-readable fallback explanation shown while polling (or None)."""
    state = state_for(job_id)
    if state["status"] == "live":
        return None
    if state["status"] == "error":
        return state.get("error") or "Live updates unavailable - refreshing periodically."
    if state["status"] == "idle":
        return "Live channel not started - refreshing periodically."
    return None
