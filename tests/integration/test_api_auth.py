"""API-level authentication, RBAC and document round-trip (offline, local MongoDB).

Exercises the real FastAPI app (`create_app`) against the shared test container:
login/refresh, `GET /users/me`, role gating, a teacher exam creation, a GridFS
question-paper upload + byte-for-byte preview, and the error envelope contract.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import httpx
import pytest_asyncio
from httpx import ASGITransport

from app.main import create_app
from tests.conftest import assert_no_secrets, make_exam_payload, make_text_pdf

PAPER_TEXT = """PHY101 Midterm
Q1. State Newton's second law of motion. (4 marks)
Q2. A body of mass 5 kg is acted on by 20 N. Find the acceleration. (6 marks)
"""


@pytest_asyncio.fixture
async def api(container: Any, settings: Any) -> Any:
    app = create_app(settings, container=container)
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


async def _login(client: httpx.AsyncClient, email: str, password: str) -> dict[str, Any]:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    return body


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# --------------------------------------------------------------------------- auth


async def test_login_and_me(api: httpx.AsyncClient, seeded: dict[str, Any], settings: Any) -> None:
    tokens = await _login(api, "teacher@demo.invalid", seeded["password"])
    resp = await api.get("/api/v1/users/me", headers=_bearer(tokens["access_token"]))
    assert resp.status_code == 200
    me = resp.json()
    assert me["role"] == "teacher"
    assert me["email"] == "teacher@demo.invalid"
    assert_no_secrets(resp.text, settings)


async def test_wrong_password_is_rejected(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    resp = await api.post("/api/v1/auth/login", json={"email": "teacher@demo.invalid", "password": "nope"})
    assert resp.status_code == 401
    err = resp.json()["error"]
    assert err["code"] in {"INVALID_CREDENTIALS", "UNAUTHORIZED"}
    assert err["request_id"]


async def test_me_requires_a_token(api: httpx.AsyncClient) -> None:
    resp = await api.get("/api/v1/users/me")
    assert resp.status_code == 401
    assert resp.json()["error"]["code"]


async def test_tampered_token_is_rejected(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    tokens = await _login(api, "student1@demo.invalid", seeded["password"])
    tampered = tokens["access_token"][:-4] + ("AAAA" if not tokens["access_token"].endswith("AAAA") else "BBBB")
    resp = await api.get("/api/v1/users/me", headers=_bearer(tampered))
    assert resp.status_code == 401


async def test_refresh_rotation_returns_new_pair(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    tokens = await _login(api, "student1@demo.invalid", seeded["password"])
    resp = await api.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert resp.status_code == 200
    rotated = resp.json()
    assert rotated["access_token"] != tokens["access_token"]
    # Re-using the old refresh token must be rejected (rotation + reuse revocation).
    reuse = await api.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert reuse.status_code in {401, 403}


# --------------------------------------------------------------------------- RBAC


async def test_student_cannot_create_an_exam(api: httpx.AsyncClient, seeded: dict[str, Any], clock: Any) -> None:
    tokens = await _login(api, "student1@demo.invalid", seeded["password"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
    ).model_dump(mode="json")
    resp = await api.post("/api/v1/exams", json=payload, headers=_bearer(tokens["access_token"]))
    assert resp.status_code == 403


async def test_student_cannot_list_teacher_exams(api: httpx.AsyncClient, seeded: dict[str, Any]) -> None:
    tokens = await _login(api, "student1@demo.invalid", seeded["password"])
    resp = await api.get("/api/v1/exams", headers=_bearer(tokens["access_token"]))
    assert resp.status_code == 403


async def test_teacher_creates_lists_and_reads_exam(
    api: httpx.AsyncClient, seeded: dict[str, Any], clock: Any
) -> None:
    tokens = await _login(api, "teacher@demo.invalid", seeded["password"])
    headers = _bearer(tokens["access_token"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
    ).model_dump(mode="json")

    created = await api.post("/api/v1/exams", json=payload, headers=headers)
    assert created.status_code == 201, created.text
    exam_id = created.json()["id"]
    assert created.json()["status"] == "DRAFT"

    listed = await api.get("/api/v1/exams", headers=headers)
    assert listed.status_code == 200
    assert any(e["id"] == exam_id for e in listed.json()["exams"])

    fetched = await api.get(f"/api/v1/exams/{exam_id}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == exam_id


# --------------------------------------------------------------------------- GridFS


async def test_question_paper_upload_and_byte_for_byte_preview(
    api: httpx.AsyncClient, seeded: dict[str, Any], clock: Any
) -> None:
    """Regression: GridFS `file_id` is a logical string while `_id` is an ObjectId."""
    tokens = await _login(api, "teacher@demo.invalid", seeded["password"])
    headers = _bearer(tokens["access_token"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
    ).model_dump(mode="json")
    exam_id = (await api.post("/api/v1/exams", json=payload, headers=headers)).json()["id"]

    pdf = make_text_pdf(PAPER_TEXT)
    upload = await api.post(
        f"/api/v1/exams/{exam_id}/question-paper",
        files={"file": ("paper.pdf", pdf, "application/pdf")},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    file_id = upload.json()["file_id"]
    assert isinstance(file_id, str) and file_id

    # The original binary must be retrievable by the logical id (this failed before
    # the `_resolve_id` fix: "Document binary is missing from GridFS").
    preview = await api.get(f"/api/v1/documents/{file_id}/preview", headers=headers)
    assert preview.status_code == 200, preview.text
    assert preview.content == pdf

    by_exam = await api.get(f"/api/v1/exams/{exam_id}/question-paper", headers=headers)
    assert by_exam.status_code == 200
    assert by_exam.content == pdf


async def test_student_cannot_preview_another_students_submission(
    api: httpx.AsyncClient, seeded: dict[str, Any], clock: Any
) -> None:
    teacher = await _login(api, "teacher@demo.invalid", seeded["password"])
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

    # A student uploading to the teacher's question-paper endpoint must be denied.
    student = await _login(api, "student1@demo.invalid", seeded["password"])
    denied = await api.post(
        f"/api/v1/exams/{exam_id}/question-paper",
        files={"file": ("paper.pdf", make_text_pdf(PAPER_TEXT), "application/pdf")},
        headers=_bearer(student["access_token"]),
    )
    assert denied.status_code in {403, 404}
