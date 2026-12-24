"""Terminal preparation failure: clear 0-question diagnosis + DRAFT rollback.

A question paper with no numbered questions (e.g. a random text image) must:
fail exactly once (never a retry loop), persist a teacher-facing
"0 questions extracted ..." warning, stream a terminal event with the reason,
return the exam to DRAFT (never stuck in PREPARING) and notify the teacher.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import httpx
import pytest_asyncio
from httpx import ASGITransport

from app.main import create_app
from tests.conftest import make_exam_payload, make_text_pdf

NO_QUESTIONS_TEXT = """Physics question paper
Instructions: read carefully and answer all sections.
The quick brown fox jumps over the lazy dog.
Bring your own calculator for the practical session.
"""


@pytest_asyncio.fixture
async def api(container: Any, settings: Any) -> Any:
    app = create_app(settings, container=container)
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


async def _login(client: httpx.AsyncClient, email: str, password: str) -> dict[str, str]:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def test_zero_question_paper_fails_once_and_returns_exam_to_draft(
    container: Any, api: httpx.AsyncClient, seeded: dict[str, Any], clock: Any
) -> None:
    headers = await _login(api, "teacher@demo.invalid", seeded["password"])
    payload = make_exam_payload(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
    ).model_dump(mode="json")
    exam_id = (await api.post("/api/v1/exams", json=payload, headers=headers)).json()["id"]

    upload = await api.post(
        f"/api/v1/exams/{exam_id}/question-paper",
        files={"file": ("paper.pdf", make_text_pdf(NO_QUESTIONS_TEXT), "application/pdf")},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text

    # Inline dispatcher: this runs the whole preparation graph synchronously.
    prep = await api.post(f"/api/v1/exams/{exam_id}/prepare", headers=headers)
    assert prep.status_code in {200, 201}, prep.text

    # 1) the job failed terminally on the FIRST attempt - no retry loop
    jobs = await container.jobs.list_by_exam(exam_id)
    assert jobs, "preparation job must exist"
    job = jobs[0]
    assert job["status"] == "FAILED", (job["status"], job.get("last_error"))
    assert int(job.get("attempts") or 0) == 1, "a validation failure must not retry"
    assert (job.get("last_error") or {}).get("code") == "QUESTIONS_NOT_EXTRACTED"

    # 2) the exam went PREPARING -> DRAFT (never stuck) with a teacher-facing warning
    exam = await container.exams.get(exam_id)
    assert exam is not None
    assert exam["status"] == "DRAFT", exam["status"]
    warnings = exam.get("validation_warnings") or []
    assert any("0 questions extracted" in str(w) for w in warnings), warnings

    # 3) a notification tells the teacher what happened
    teacher_user = await container.users.get_by_email("teacher@demo.invalid")
    assert teacher_user is not None
    notifications = await container.notifications.find_many(
        {"user_id": teacher_user["id"]}, limit=20
    )
    prep_notes = [n for n in notifications if n.get("type") == "preparation_failed"]
    assert prep_notes, [n.get("type") for n in notifications]
    assert "0 questions extracted" in str(prep_notes[0].get("body") or "")

    # 4) the streamed events say the same thing (what the Processing tab shows)
    events = await container.progress.list_for_job(job["id"], after_seq=0, limit=200)
    messages = [str(e.get("message") or "") for e in events]
    assert any("0 questions extracted" in m for m in messages), messages
    assert any("Job failed (QUESTIONS_NOT_EXTRACTED)" in m for m in messages), messages
    assert any("returned to DRAFT" in m for m in messages), messages

    # 5) the rollback is on the immutable audit trail
    audits = await container.audit.find_many({"exam_id": exam_id}, limit=50)
    assert any(a.get("action") == "exam.preparation_failed" for a in audits), [
        a.get("action") for a in audits
    ]

    # 6) recovery is real: re-upload a proper paper and prepare again succeeds
    good_paper = """PHY101 Midterm
Q1. State Newton's second law of motion. (4 marks)
Q2. A body of mass 5 kg is acted on by 20 N. Find the acceleration. (6 marks)
"""
    replace = await api.post(
        f"/api/v1/exams/{exam_id}/question-paper",
        files={"file": ("paper.pdf", make_text_pdf(good_paper), "application/pdf")},
        headers=headers,
    )
    assert replace.status_code == 201, replace.text
    retry = await api.post(f"/api/v1/exams/{exam_id}/prepare", headers=headers)
    assert retry.status_code in {200, 201}, retry.text
    exam_after = await container.exams.get(exam_id)
    assert exam_after is not None
    assert exam_after["status"] in {"PREPARING", "READY"}, exam_after["status"]
