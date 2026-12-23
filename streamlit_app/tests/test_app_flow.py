"""End-to-end UI flows with Streamlit's AppTest (fully offline).

The API client is replaced by a scripted fake so no socket is opened; the tests
assert role routing (role comes from the backend login payload), page rendering
and the auth gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

streamlit = pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from streamlit_app.api import gateway  # noqa: E402
from streamlit_app.state import session as ses  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

TEACHER_DASH = {
    "teacher_id": "t1",
    "org_id": "o1",
    "class_count": 2,
    "exam_counts_by_status": {"OPEN": 1, "DRAFT": 1},
    "pending_review_exams": [
        {"exam_id": "e1", "title": "Mid-term", "status": "REVIEW_PENDING", "updated_at": None}
    ],
    "unread_notifications": 3,
    "recent_exams": [
        {
            "exam_id": "e1",
            "title": "Mid-term assessment",
            "status": "OPEN",
            "max_marks": 50,
            "updated_at": "2026-12-20T10:00:00Z",
        }
    ],
}

STUDENT_DASH = {
    "student_id": "s1",
    "org_id": "o1",
    "class_count": 1,
    "open_exams": [
        {
            "exam_id": "e1",
            "title": "Mid-term assessment",
            "exam_type": "midterm",
            "deadline_at": "2026-12-30T23:59:00Z",
            "opens_at": "2026-12-20T09:00:00Z",
            "has_question_paper": True,
        }
    ],
    "upcoming_exams": [],
    "declared_results": [],
    "open_grievances": 0,
    "unread_notifications": 1,
}


class FakeApiClient:
    """Scripted stand-in for ApiClient: canned responses, zero network."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.base_url = "http://api.test"
        self.log: list[tuple[str, str]] = []

    # ------------------------------------------------------------- plumbing
    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        self.log.append((method.upper(), path))
        if path == "/health/live":
            return {"status": "ok"}
        return self.get(path, **kwargs)

    def get(self, path: str, **kwargs: Any) -> Any:
        self.log.append(("GET", path))
        if path.endswith("/teacher/dashboard"):
            return TEACHER_DASH
        if path.endswith("/student/dashboard"):
            return STUDENT_DASH
        if path.endswith("/notifications"):
            return {"notifications": [], "unread": 0}
        if path.endswith("/exams") or path.endswith("/student/exams"):
            return [] if path.endswith("/student/exams") else {"exams": []}
        if path.endswith("/jobs") or path.endswith("/grievances"):
            return []
        return {}

    def post(self, path: str, **kwargs: Any) -> Any:
        self.log.append(("POST", path))
        if path.endswith("/auth/login"):
            return {
                "access_token": "a",
                "refresh_token": "r",
                "expires_in": 900,
                "user": {"id": "u", "role": "teacher", "name": "Tina", "email": "t@x.invalid"},
            }
        return {"message": "ok"}

    def patch(self, path: str, **kwargs: Any) -> Any:
        self.log.append(("PATCH", path))
        return {}

    def delete(self, path: str, **kwargs: Any) -> Any:
        self.log.append(("DELETE", path))
        return {"message": "deleted"}

    def upload(self, path: str, **kwargs: Any) -> Any:
        self.log.append(("UPLOAD", path))
        return {"id": "doc1"}

    def login(self, email: str, password: str) -> dict[str, Any]:
        self.log.append(("POST", "/api/v1/auth/login"))
        return {
            "access_token": "a",
            "refresh_token": "r",
            "expires_in": 900,
            "user": {"id": "u", "role": "teacher", "name": "Tina", "email": "t@x.invalid"},
        }

    def logout(self, refresh_token: str | None = None, *, all_sessions: bool = False) -> Any:
        return {"message": "Logged out."}

    def refresh_now(self) -> bool:
        return False

    def close(self) -> None:
        return None

    def stream_sse(self, *args: Any, **kwargs: Any):
        return iter(())


@pytest.fixture
def fake_api(monkeypatch) -> type[FakeApiClient]:
    monkeypatch.setattr(gateway, "ApiClient", FakeApiClient)
    return FakeApiClient


def _auth(role: str, name: str) -> dict[str, Any]:
    return {
        "access_token": "a",
        "refresh_token": "r",
        "expires_at": 9_999_999_999,
        "user": {"id": "u1", "role": role, "name": name, "email": f"{role}@x.invalid"},
        "obtained_at": 0,
    }


def _run(at: AppTest) -> AppTest:
    return at.run(timeout=20)


def _texts(at: AppTest) -> str:
    elements = [
        *at.markdown,
        *at.caption,
        *at.title,
        *at.header,
        *at.subheader,
        *at.info,
        *at.text,
        *at.success,
        *at.warning,
        *at.error,
    ]
    return " | ".join(str(m.value) for m in elements)


# ------------------------------------------------------------------ auth gate
def test_unauthenticated_users_see_login_screen(fake_api):
    at = _run(AppTest.from_file(str(APP_PATH)))
    assert not at.exception
    keys = [w.key for w in at.text_input]
    assert "login_email" in keys and "login_password" in keys
    assert "Sign in" in _texts(at)


def test_login_screen_states_registration_is_admin_managed(fake_api):
    at = _run(AppTest.from_file(str(APP_PATH)))
    assert "provisioned by your administrator" in _texts(at)


def test_login_form_failure_shows_backend_error(fake_api, monkeypatch):
    def deny(self: FakeApiClient, email: str, password: str) -> dict:
        from streamlit_app.api.client import ApiError

        raise ApiError("Invalid email or password.", code="INVALID_CREDENTIALS", status_code=401)

    monkeypatch.setattr(FakeApiClient, "login", deny)
    at = AppTest.from_file(str(APP_PATH))
    _run(at)
    at.text_input(key="login_email").set_value("x@y.invalid")
    at.text_input(key="login_password").set_value("wrong")
    # submit the form (form submit buttons are exposed as buttons in AppTest)
    submits = [b for b in at.button if "Sign in" in (b.label or "")]
    assert submits, "login submit button not found"
    submits[0].click()
    _run(at)
    assert not at.session_state.get(ses.AUTH_KEY)  # no session was created
    assert "Invalid email or password" in _texts(at)


def test_successful_login_stores_backend_role(fake_api, monkeypatch):
    monkeypatch.setattr(
        FakeApiClient,
        "login",
        lambda self, email, password: {
            "access_token": "a",
            "refresh_token": "r",
            "expires_in": 900,
            "user": {"id": "u1", "role": "student", "name": "Sam", "email": "s@x.invalid"},
        },
    )
    at = AppTest.from_file(str(APP_PATH))
    _run(at)
    at.text_input(key="login_email").set_value("s@x.invalid")
    at.text_input(key="login_password").set_value("pw")
    next(b for b in at.button if "Sign in" in (b.label or "")).click()
    _run(at)
    auth = at.session_state.get(ses.AUTH_KEY)
    assert auth is not None
    assert auth["user"]["role"] == "student"  # role from backend, not a UI choice


# ------------------------------------------------------------ role routing
def test_teacher_session_opens_teacher_overview(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("teacher", "Tina")
    _run(at)
    assert not at.exception
    text = _texts(at)
    assert "Classroom overview" in text
    assert "Tina" in _texts(at)  # sidebar identity


def test_student_session_opens_student_overview(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("student", "Sam")
    _run(at)
    assert not at.exception
    assert "Your assessment desk" in _texts(at)


def test_unknown_role_gets_graceful_message(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("ai_service", "Bot")
    _run(at)
    assert not at.exception
    assert "no console view" in _texts(at)


def test_sidebar_offers_sign_out(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("teacher", "Tina")
    _run(at)
    labels = [b.label for b in at.sidebar.button]
    assert "Sign out" in labels


# ----------------------------------------------------------- session expiry
def test_expired_session_returns_to_login_with_notice(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    stale = _auth("teacher", "Tina")
    stale["expires_at"] = 1  # long expired
    at.session_state[ses.AUTH_KEY] = stale
    _run(at)
    # refresh_now() -> False clears the session and queues the expiry flash
    assert not at.session_state.get(ses.AUTH_KEY)
    assert "Sign in" in _texts(at)


def test_flash_message_is_rendered_once(fake_api):
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.FLASH_KEY] = {"message": "Signed out.", "kind": "success"}
    _run(at)
    assert "Signed out." in _texts(at)
    assert ses.FLASH_KEY not in at.session_state  # one-shot: consumed on render


# -------------------------------------------------- empty-state rendering
def test_student_overview_renders_empty_state_without_error(fake_api, monkeypatch):
    """Regression: theme.empty_state must resolve when no exams are open."""
    empty_dash = {
        "student_id": "s1",
        "org_id": "o1",
        "class_count": 0,
        "open_exams": [],
        "upcoming_exams": [],
        "declared_results": [],
        "open_grievances": 0,
        "unread_notifications": 0,
    }
    monkeypatch.setattr(
        "streamlit_app.tests.test_app_flow.STUDENT_DASH", empty_dash
    )
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("student", "Sam")
    _run(at)
    assert not at.exception, f"page crashed: {at.exception}"
    assert "No open exams right now." in _texts(at)


def test_teacher_overview_renders_empty_state_without_error(fake_api, monkeypatch):
    """Regression: teacher dashboard with no exams hits every theme.empty_state branch."""
    empty_dash = {
        "teacher_id": "t1",
        "org_id": "o1",
        "class_count": 0,
        "exam_counts_by_status": {},
        "pending_review_exams": [],
        "unread_notifications": 0,
        "recent_exams": [],
    }
    monkeypatch.setattr(
        "streamlit_app.tests.test_app_flow.TEACHER_DASH", empty_dash
    )
    at = AppTest.from_file(str(APP_PATH))
    at.session_state[ses.AUTH_KEY] = _auth("teacher", "Tina")
    _run(at)
    assert not at.exception, f"page crashed: {at.exception}"
    assert "No exams yet." in _texts(at)
