"""Security controls: token forgery, RBAC envelope, cross-org isolation, rate limiting.

Everything runs offline against the shared test container; no secret value ever
appears in an assertion message or response body (checked with `assert_no_secrets`).
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import jwt as pyjwt
import pytest_asyncio
from httpx import ASGITransport

from app.auth.passwords import hash_password
from app.main import create_app
from tests.conftest import assert_no_secrets, make_exam_payload

TEACHER_EMAIL = "teacher@demo.invalid"
OTHER_ORG_TEACHER = "intruder@other.invalid"


def _b64url(data: dict[str, Any]) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@pytest_asyncio.fixture
async def api(container: Any, settings: Any) -> Any:
    app = create_app(settings, container=container)
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        yield client


async def _login(client: httpx.AsyncClient, email: str, password: str) -> dict[str, Any]:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# --------------------------------------------------------------------------- tokens


async def test_alg_none_token_is_rejected(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    now = int(datetime.now(UTC).timestamp())
    payload = {
        "sub": seeded["teacher"]["id"],
        "org_id": seeded["org_id"],
        "role": "teacher",
        "sid": "ses_forged",
        "type": "access",
        "jti": "forged",
        "iat": now,
        "exp": now + 600,
    }
    token = f"{_b64url({'alg': 'none', 'typ': 'JWT'})}.{_b64url(payload)}."
    resp = await api.get("/api/v1/users/me", headers=_bearer(token))
    assert resp.status_code == 401


async def test_wrong_secret_token_is_rejected(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    now = datetime.now(UTC)
    token = pyjwt.encode(
        {
            "sub": seeded["teacher"]["id"],
            "org_id": seeded["org_id"],
            "role": "teacher",
            "sid": "ses_forged",
            "type": "access",
            "jti": "forged",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        "not-the-server-secret-0123456789abcdef",
        algorithm="HS256",
    )
    resp = await api.get("/api/v1/users/me", headers=_bearer(token))
    assert resp.status_code == 401


async def test_expired_token_is_rejected(api: httpx.AsyncClient, seeded: dict[str, Any], settings: Any) -> None:
    now = datetime.now(UTC)
    token = pyjwt.encode(
        {
            "sub": seeded["teacher"]["id"],
            "org_id": seeded["org_id"],
            "role": "teacher",
            "sid": "ses_expired",
            "type": "access",
            "jti": "expired",
            "iat": int((now - timedelta(hours=2)).timestamp()),
            "exp": int((now - timedelta(hours=1)).timestamp()),
        },
        settings.jwt_secret_key,
        algorithm="HS256",
    )
    resp = await api.get("/api/v1/users/me", headers=_bearer(token))
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "TOKEN_EXPIRED"


async def test_refresh_token_cannot_be_used_as_access_token(
    api: httpx.AsyncClient, seeded: dict[str, Any]
) -> None:
    tokens = await _login(api, TEACHER_EMAIL, seeded["password"])
    resp = await api.get("/api/v1/users/me", headers=_bearer(tokens["refresh_token"]))
    assert resp.status_code == 401


# --------------------------------------------------------------------------- RBAC / isolation


async def test_permission_denied_uses_the_error_envelope(
    api: httpx.AsyncClient, seeded: dict[str, Any]
) -> None:
    tokens = await _login(api, "student1@demo.invalid", seeded["password"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=datetime.now(UTC) + timedelta(hours=1),
        deadline_at=datetime.now(UTC) + timedelta(hours=3),
        grievance_deadline_at=datetime.now(UTC) + timedelta(hours=27),
    ).model_dump(mode="json")
    resp = await api.post("/api/v1/exams", json=payload, headers=_bearer(tokens["access_token"]))
    assert resp.status_code == 403
    err = resp.json()["error"]
    assert err["code"] == "PERMISSION_DENIED"
    assert err["details"]["required_permission"]
    assert err["request_id"]


async def test_cross_org_exam_access_is_not_leaked(
    api: httpx.AsyncClient, container: Any, seeded: dict[str, Any], clock: Any
) -> None:
    """A teacher from another organization must not learn that the exam exists."""
    teacher = await _login(api, TEACHER_EMAIL, seeded["password"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
    ).model_dump(mode="json")
    exam_id = (
        await api.post("/api/v1/exams", json=payload, headers=_bearer(teacher["access_token"]))
    ).json()["id"]

    other_org = await container.orgs.create("Other College", "other-college", clock.now())
    await container.users.create(
        org_id=other_org["id"],
        email=OTHER_ORG_TEACHER,
        name="Other Teacher",
        role="teacher",
        password_hash=hash_password(seeded["password"]),
        now=clock.now(),
    )
    intruder = await _login(api, OTHER_ORG_TEACHER, seeded["password"])
    resp = await api.get(f"/api/v1/exams/{exam_id}", headers=_bearer(intruder["access_token"]))
    assert resp.status_code in {403, 404}
    assert exam_id not in resp.text

    listed = await api.get("/api/v1/exams", headers=_bearer(intruder["access_token"]))
    assert listed.status_code == 200
    assert exam_id not in listed.text


async def test_unknown_route_returns_the_error_envelope(api: httpx.AsyncClient) -> None:
    resp = await api.get("/api/v1/definitely-not-a-route")
    assert resp.status_code == 404
    body = resp.json()
    assert "error" in body
    assert body["error"]["request_id"]


# --------------------------------------------------------------------------- rate limiting


async def test_login_rate_limit_returns_429_with_retry_after(
    container: Any, settings: Any, seeded: dict[str, Any]
) -> None:
    tight = settings.model_copy(update={"login_rate_limit_per_minute": 3})
    app = create_app(tight, container=container)
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        statuses = []
        for _ in range(5):
            resp = await client.post(
                "/api/v1/auth/login",
                json={"email": TEACHER_EMAIL, "password": seeded["password"]},
            )
            statuses.append(resp.status_code)
        assert statuses[:3] == [200, 200, 200]
        assert all(s == 429 for s in statuses[3:])
        limited = await client.post(
            "/api/v1/auth/login", json={"email": TEACHER_EMAIL, "password": seeded["password"]}
        )
        assert limited.headers["Retry-After"]
        assert limited.json()["error"]["code"] == "RATE_LIMITED"


# --------------------------------------------------------------------------- observability output


async def test_health_metrics_never_leaks_credentials(
    api: httpx.AsyncClient, settings: Any
) -> None:
    resp = await api.get("/health/metrics")
    assert resp.status_code == 200
    assert_no_secrets(resp.text, settings)
    body = resp.json()
    assert "observability" in body or "langfuse" in str(body).lower() or "metrics" in str(body).lower()


async def test_login_error_does_not_reveal_which_field_failed(
    api: httpx.AsyncClient, seeded: dict[str, Any]
) -> None:
    unknown = await api.post(
        "/api/v1/auth/login", json={"email": "nobody@demo.invalid", "password": seeded["password"]}
    )
    wrong_pw = await api.post(
        "/api/v1/auth/login", json={"email": TEACHER_EMAIL, "password": "wrong-password"}
    )
    assert unknown.status_code == wrong_pw.status_code == 401
    # Identical, non-enumerating message: an attacker cannot tell whether the email exists.
    assert unknown.json()["error"]["code"] == wrong_pw.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert unknown.json()["error"]["message"] == wrong_pw.json()["error"]["message"]
