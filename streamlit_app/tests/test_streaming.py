"""SSE stream registry + polling reconciliation (pure logic, no sockets)."""

from __future__ import annotations

import pytest

from streamlit_app.api import streaming


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch) -> dict:
    """Route the registry to a plain dict so no Streamlit runtime is needed."""
    registry: dict = {}
    monkeypatch.setattr(streaming, "store", lambda: registry)
    return registry


def test_ingest_appends_and_dedupes_by_event_id():
    assert streaming.ingest("j1", {"id": "1", "stage": "ocr"}) is True
    assert streaming.ingest("j1", {"id": "1", "stage": "ocr"}) is False  # replayed
    assert streaming.ingest("j1", {"id": "2", "stage": "rubric"}) is True
    events = streaming.events("j1")
    assert [e["stage"] for e in events] == ["ocr", "rubric"]
    assert streaming.state_for("j1")["last_id"] == "2"


def test_ingest_without_id_always_appends():
    streaming.ingest("j2", {"stage": "a"})
    streaming.ingest("j2", {"stage": "a"})
    assert len(streaming.events("j2")) == 2


def test_ingest_tags_source():
    streaming.ingest("j3", {"id": "1"}, source="poll")
    assert streaming.events("j3")[0]["source"] == "poll"


def test_mark_and_status_lifecycle():
    assert streaming.status("j4") == "idle"
    streaming.mark("j4", "live")
    assert streaming.status("j4") == "live"
    streaming.mark("j4", "error", error="gone")
    assert streaming.status("j4") == "error"
    assert streaming.state_for("j4")["error"] == "gone"


def test_reset_forgets_the_job():
    streaming.ingest("j5", {"id": "1"})
    streaming.reset("j5")
    assert streaming.status("j5") == "idle"
    assert streaming.events("j5") == []


def test_should_poll_until_live_or_done():
    assert streaming.should_poll("j6") is True  # idle
    streaming.mark("j6", "live")
    assert streaming.should_poll("j6") is False
    streaming.mark("j6", "done")
    assert streaming.should_poll("j6") is False
    streaming.mark("j6", "error")
    assert streaming.should_poll("j6") is True


def test_reconcile_poll_appends_only_on_change():
    job = {"status": "RUNNING", "stage": "ocr", "progress": 40}
    assert streaming.reconcile_poll("j7", job) is True
    assert streaming.reconcile_poll("j7", dict(job)) is False  # unchanged
    job["stage"] = "rubric"
    assert streaming.reconcile_poll("j7", job) is True
    assert len(streaming.events("j7")) == 2
    # poll events never lose their source tag
    assert all(e["source"] == "poll" for e in streaming.events("j7"))


def test_reconcile_poll_ignores_non_dict():
    assert streaming.reconcile_poll("j8", None) is False  # type: ignore[arg-type]


def test_terminal_statuses_end_polling_via_done_mark():
    assert streaming._is_terminal({"event": "done"})
    assert streaming._is_terminal({"event": "progress", "data": {"status": "COMPLETED"}})
    assert streaming._is_terminal({"event": "progress", "data": {"status": "failed"}})
    assert not streaming._is_terminal({"event": "progress", "data": {"status": "progress"}})
    assert not streaming._is_terminal({"event": "progress", "data": {"status": "awaiting_approval"}})


def test_safe_json_is_defensive():
    assert streaming._safe_json('{"a": 1}') == {"a": 1}
    assert streaming._safe_json("not-json") == {}
    assert streaming._safe_json("[1, 2]") == {}
    assert streaming._safe_json("") == {}


def test_stream_note_states():
    assert streaming.stream_note("n1") == "Live channel not started - refreshing periodically."
    streaming.mark("n1", "live")
    assert streaming.stream_note("n1") is None
    streaming.mark("n1", "error", error="Live channel lost.")
    assert streaming.stream_note("n1") == "Live channel lost."
    streaming.mark("n1", "done")
    assert streaming.stream_note("n1") is None  # finalised: no channel note
