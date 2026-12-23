"""Session-state auth helpers (st.session_state replaced by a plain dict)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit_app.state import session as ses  # noqa: E402


@pytest.fixture(autouse=True)
def fake_state(monkeypatch) -> dict:
    """Run every helper against a plain dict instead of a live Streamlit runtime."""
    state: dict = {}
    monkeypatch.setattr(ses, "st", SimpleNamespace(session_state=state))
    return state


def _token_payload(expires_in: int = 900) -> dict:
    return {
        "access_token": "a1",
        "refresh_token": "r1",
        "expires_in": expires_in,
        "user": {"id": "u1", "role": "teacher", "name": "Tina", "email": "t@x.invalid"},
    }


def test_set_auth_stores_tokens_user_and_expiry():
    ses.set_auth(_token_payload())
    assert ses.is_authenticated()
    assert ses.role() == "teacher"
    assert ses.user_name() == "Tina"
    assert ses.user_id() == "u1"
    assert not ses.is_expired(skew=0)
    assert ses.seconds_until_expiry() > 800


def test_role_comes_from_backend_payload_only():
    ses.set_auth(_token_payload())
    assert ses.role() != ""  # never user-selected; taken from the JWT response user


def test_clear_auth_removes_session():
    ses.set_auth(_token_payload())
    ses.clear_auth()
    assert not ses.is_authenticated()
    assert ses.role() == ""


def test_update_tokens_rotates_and_keeps_user():
    ses.set_auth(_token_payload())
    ses.update_tokens({"access_token": "a2", "refresh_token": "r2", "expires_in": 600})
    auth = ses.auth()
    assert auth["access_token"] == "a2"
    assert auth["refresh_token"] == "r2"
    assert auth["user"]["role"] == "teacher"  # user survives rotation


def test_is_expired_uses_skew_window():
    ses.set_auth(_token_payload(expires_in=20))
    assert not ses.is_expired(skew=0)
    assert ses.is_expired(skew=45)  # within proactive-refresh skew


def test_flash_is_one_shot():
    ses.set_flash("Saved.", kind="success")
    flash = ses.pop_flash()
    assert flash == {"message": "Saved.", "kind": "success"}
    assert ses.pop_flash() is None


def test_ensure_fresh_session_is_noop_when_fresh(monkeypatch):
    ses.set_auth(_token_payload(expires_in=900))
    called = {"n": 0}

    class _Client:
        def refresh_now(self) -> bool:
            called["n"] += 1
            return True

    monkeypatch.setattr("streamlit_app.api.gateway.get_client", lambda: _Client())
    ses.ensure_fresh_session()
    assert called["n"] == 0  # far from expiry: no refresh attempt
    assert ses.is_authenticated()


def test_ensure_fresh_session_clears_on_failed_refresh(monkeypatch):
    ses.set_auth(_token_payload(expires_in=10))  # inside the skew window
    ses.set_flash("previous", kind="info")

    class _Client:
        def refresh_now(self) -> bool:
            return False

    monkeypatch.setattr("streamlit_app.api.gateway.get_client", lambda: _Client())
    ses.ensure_fresh_session()
    assert not ses.is_authenticated()
    flash = ses.pop_flash()
    assert flash and "expired" in flash["message"].lower()
