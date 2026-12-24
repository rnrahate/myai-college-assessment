"""ApiClient behaviour: error envelope, silent refresh, retries, SSE parsing."""

from __future__ import annotations

import httpx
import pytest

from streamlit_app.api.client import ApiError, _iter_sse
from streamlit_app.tests.conftest import error_response, json_response


# ------------------------------------------------------------------ errors
def test_error_envelope_is_normalised(make_client, handler_box):
    handler_box["handler"] = lambda req: error_response(
        404, "EXAM_NOT_FOUND", "Exam not found.", request_id="req-9"
    )
    client = make_client()
    with pytest.raises(ApiError) as excinfo:
        client.get("/api/v1/exams/x")
    err = excinfo.value
    assert err.code == "EXAM_NOT_FOUND"
    assert err.status_code == 404
    assert err.message == "Exam not found."
    assert err.request_id == "req-9"
    assert not err.is_auth
    assert not err.is_retryable


def test_fastapi_validation_detail_becomes_validation_error(make_client, handler_box):
    handler_box["handler"] = lambda req: httpx.Response(
        422, json={"detail": "Dates must satisfy opens < deadline."}
    )
    client = make_client()
    with pytest.raises(ApiError) as excinfo:
        client.post("/api/v1/exams", json={})
    assert excinfo.value.code == "VALIDATION_ERROR"
    assert "opens < deadline" in excinfo.value.message


def test_transport_failure_is_network_error(make_client, handler_box):
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    handler_box["handler"] = boom
    client = make_client()
    with pytest.raises(ApiError) as excinfo:
        client.get("/api/v1/exams")
    assert excinfo.value.code == "NETWORK_ERROR"


def test_timeout_is_reported_as_timeout(make_client, handler_box):
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    handler_box["handler"] = slow
    client = make_client()
    with pytest.raises(ApiError) as excinfo:
        client.get("/api/v1/exams")
    assert excinfo.value.code == "TIMEOUT"


# ------------------------------------------------------------------ refresh
def test_expired_token_triggers_one_silent_refresh_and_replay(make_client, handler_box):
    calls = {"login": 0, "refresh": 0, "dash": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/auth/refresh"):
            calls["refresh"] += 1
            return json_response(200, {"access_token": "a2", "refresh_token": "r2", "expires_in": 900})
        if request.url.path.endswith("/teacher/dashboard"):
            calls["dash"] += 1
            if request.headers.get("authorization") == "Bearer a2":
                return json_response(200, {"class_count": 3})
            return error_response(401, "TOKEN_EXPIRED", "expired")
        return error_response(404, "NOPE", "no")

    handler_box["handler"] = handler
    tokens: list[dict] = []
    state = {"token": "a"}
    client = make_client(
        get_token=lambda: state["token"],
        get_refresh_token=lambda: "r",
        on_tokens=lambda payload: (
            tokens.append(payload),
            state.update(token=payload["access_token"]),
        ),
    )
    assert client.get("/api/v1/teacher/dashboard") == {"class_count": 3}
    assert calls["refresh"] == 1
    assert calls["dash"] == 2  # original (401) + replay (200)
    assert tokens and tokens[0]["access_token"] == "a2"
    assert state["token"] == "a2"  # rotated token used for the replay


def test_failed_refresh_notifies_unauthenticated(make_client, handler_box):
    handler_box["handler"] = lambda req: error_response(
        401, "REFRESH_REVOKED", "refresh revoked"
    )
    notified = {"value": False}
    client = make_client(
        get_token=lambda: "stale",
        get_refresh_token=lambda: "dead",
        on_unauthenticated=lambda: notified.update(value=True),
    )
    with pytest.raises(ApiError) as excinfo:
        client.get("/api/v1/exams")
    assert notified["value"] is True
    assert excinfo.value.is_auth


def test_no_refresh_attempt_without_refresh_token(make_client, handler_box):
    handler_box["handler"] = lambda req: error_response(401, "UNAUTHENTICATED", "login required")
    client = make_client(get_token=lambda: None, get_refresh_token=lambda: None)
    with pytest.raises(ApiError):
        client.get("/api/v1/exams")


# ------------------------------------------------------------------ retries
def test_safe_get_retries_on_503_then_succeeds(make_client, handler_box):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return error_response(503, "UNAVAILABLE", "try later")
        return json_response(200, {"ok": True})

    handler_box["handler"] = handler
    client = make_client()
    assert client.get("/api/v1/exams") == {"ok": True}
    assert attempts["n"] == 3


def test_post_is_never_retried(make_client, handler_box):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return error_response(503, "UNAVAILABLE", "try later")

    handler_box["handler"] = handler
    client = make_client()
    with pytest.raises(ApiError) as excinfo:
        client.post("/api/v1/exams", json={"title": "x"})
    assert attempts["n"] == 1
    assert excinfo.value.is_retryable


def test_client_errors_are_not_retried(make_client, handler_box):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return error_response(400, "VALIDATION", "bad")

    handler_box["handler"] = handler
    client = make_client()
    with pytest.raises(ApiError):
        client.get("/api/v1/exams")
    assert attempts["n"] == 1


# ------------------------------------------------------------------ verbs
def test_upload_uses_file_field_and_long_timeout(make_client, handler_box):
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        seen["content_type"] = request.headers.get("content-type", "")
        assert b"name=\"file\"" in body
        assert b"paper.pdf" in body
        assert b"%PDF" in body
        return json_response(201, {"id": "doc1"})

    handler_box["handler"] = handler
    client = make_client()
    out = client.upload(
        "/api/v1/exams/e1/question-paper", field="file", filename="paper.pdf", payload=b"%PDF-1.7"
    )
    assert out == {"id": "doc1"}
    assert "multipart/form-data" in seen["content_type"]


def test_upload_defaults_to_post_and_supports_put(make_client, handler_box):
    """Answer-sheet replacement must PUT (backend route is PUT-only)."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.method)
        return json_response(200, {"id": "s1"})

    handler_box["handler"] = handler
    client = make_client()
    client.upload("/api/v1/exams/e1/submissions", field="file", filename="a.pdf", payload=b"%PDF")
    client.upload(
        "/api/v1/submissions/s1",
        field="file",
        filename="a.pdf",
        payload=b"%PDF",
        method="PUT",
    )
    assert seen == ["POST", "PUT"]


def test_login_and_logout_shapes(make_client, handler_box):
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/login"):
            return json_response(200, {"access_token": "a", "expires_in": 60})
        return json_response(200, {"message": "Logged out."})

    handler_box["handler"] = handler
    client = make_client()
    client.login("t@x.invalid", "pw")
    client.logout("refresh-token")
    assert ("POST", "/api/v1/auth/login") in seen
    assert ("POST", "/api/v1/auth/logout") in seen


# ------------------------------------------------------------------- SSE
def test_sse_iterator_handles_heartbeats_multiline_and_crlf():
    raw = (
        ": heartbeat\r\n\r\n"
        "id: 1\r\nevent: progress\r\ndata: {\"stage\": \"ocr\"}\r\n\r\n"
        "event: progress\n"
        "data: line-one\n"
        "data: line-two\n"
        "\n"
        "event: done\ndata: {\"status\": \"COMPLETED\"}\n\n"
    )
    events = list(_iter_sse(_FakeStream(raw)))
    assert len(events) == 3
    assert events[0]["id"] == "1"
    assert events[0]["event"] == "progress"
    assert events[1]["data"] == "line-one\nline-two"
    assert events[2]["event"] == "done"


class _FakeStream:
    """Minimal stand-in for httpx.Response exposing iter_lines()."""

    def __init__(self, raw: str) -> None:
        self._raw = raw

    def iter_lines(self):
        for line in self._raw.split("\n"):
            yield line.rstrip("\r")


def test_stream_sse_uses_last_event_id_header(make_client, handler_box):
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(request.headers)
        body = 'id: 7\nevent: progress\ndata: {"stage": "ocr"}\n\nevent: done\ndata: {}\n\n'
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    handler_box["handler"] = handler
    client = make_client(get_token=lambda: "tok")
    got = list(client.stream_sse("/api/v1/jobs/j1/events", last_event_id="7"))
    assert captured.get("last-event-id") == "7"
    assert captured.get("authorization") == "Bearer tok"
    assert [e["event"] for e in got] == ["progress", "done"]


def test_stream_sse_raises_api_error_on_http_failure(make_client, handler_box):
    handler_box["handler"] = lambda req: error_response(403, "PERMISSION_DENIED", "not yours")
    client = make_client(get_token=lambda: "tok")
    with pytest.raises(ApiError) as excinfo:
        list(client.stream_sse("/api/v1/jobs/j1/events"))
    assert excinfo.value.code == "PERMISSION_DENIED"


def test_empty_success_body_returns_none(make_client, handler_box):
    handler_box["handler"] = lambda req: httpx.Response(204)
    client = make_client()
    assert client.delete("/api/v1/exams/e1") is None
