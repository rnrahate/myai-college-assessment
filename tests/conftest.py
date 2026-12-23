"""Shared pytest fixtures for MyAI College V1.

Ground rules (AGENTS.md):
- Tests NEVER load the owner's `.env` decisions: every test builds an explicit
  `Settings` with offline fixtures, non-production env and all live/paid/real-data
  gates OFF. Provider keys that happen to exist in the environment are never used
  because `ai_mode=offline_fixture` short-circuits the gateway.
- Local MongoDB only (`TEST_MONGO_URI` overrides). Every test gets a unique database
  that is dropped on teardown, including its LangGraph checkpoint database.
- Dispatch is inline; no Redis, no network (bus disabled, tracing disabled).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from io import BytesIO
from typing import Any

import pytest
import pytest_asyncio
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ai_engine.deps import FaultInjector
from ai_engine.jobs.dispatch import InlineDispatcher
from app.core.clock import FixedClock
from app.core.config import Settings

TEST_MONGO_URI = os.environ.get("TEST_MONGO_URI", "mongodb://127.0.0.1:27017")
# The clock starts at "now" (truncated) because JWT verification uses wall-clock time
# while business deadlines use the injected clock: a fixed date in the past would make
# freshly issued tokens look expired. All exam deadlines in tests are relative anyway.
TEST_START = datetime.now(UTC).replace(microsecond=0)

# Explicit test settings: never inherits the owner's production decisions from `.env`.
TEST_SETTINGS_KWARGS: dict[str, Any] = {
    "mongodb_uri": TEST_MONGO_URI,
    "app_env": "staging",
    "ai_mode": "offline_fixture",
    "allow_live_ai_calls": False,
    "allow_paid_ai_calls": False,
    "allow_real_student_data": False,
    "allow_offline_fixtures_in_production": False,
    "dispatch_mode": "inline",
    "atlas_vector_search_enabled": False,
    "langsmith_tracing": False,
    "langfuse_enabled": False,
    "trace_io_enabled": False,
    "jwt_secret_key": "unit-test-jwt-secret-key-0123456789abcdef0123456789abcdef",
}


@pytest.fixture
def settings() -> Settings:
    """Isolated, offline, non-production Settings with a unique database name."""
    db = f"myai_college_test_{uuid.uuid4().hex[:10]}"
    return Settings(
        **TEST_SETTINGS_KWARGS,
        mongodb_database=db,
        mongodb_checkpoint_database=f"{db}_ckpt",
    )


@pytest_asyncio.fixture
async def container(settings: Settings) -> AsyncIterator[Any]:
    """Application container bound to a unique test database (dropped on teardown)."""
    from app.container import build_container

    c = build_container(settings, with_bus=False)
    c.clock = FixedClock(TEST_START)
    c.dispatcher = InlineDispatcher(c)
    c.faults = FaultInjector()
    await c.startup()
    assert c.ready, f"test container failed to start: {c.container_error}"
    try:
        yield c
    finally:
        try:
            await c.mongo.client.drop_database(settings.mongodb_database)
            await c.mongo.client.drop_database(settings.mongodb_checkpoint_database)
        finally:
            await c.shutdown()


@pytest.fixture
def clock(container: Any) -> FixedClock:
    """Controllable clock shared with the container (deadlines are deterministic)."""
    return container.clock


@pytest_asyncio.fixture
async def seeded(container: Any, settings: Settings, clock: FixedClock) -> AsyncIterator[dict[str, Any]]:
    """Synthetic org + teacher + 2 students + subject + class + enrollments."""
    from scripts.seed_demo_data import DEMO_PASSWORD, seed

    data = await seed(mongo=container.mongo, now=clock.now(), settings=settings)
    data["password"] = DEMO_PASSWORD
    yield data


@pytest_asyncio.fixture
async def teacher(container: Any, seeded: dict[str, Any]) -> dict[str, Any]:
    user = await container.users.get_by_email("teacher@demo.invalid")
    assert user is not None
    return user


@pytest_asyncio.fixture
async def student(container: Any, seeded: dict[str, Any]) -> dict[str, Any]:
    user = await container.users.get_by_email("student1@demo.invalid")
    assert user is not None
    return user


@pytest_asyncio.fixture
async def student2(container: Any, seeded: dict[str, Any]) -> dict[str, Any]:
    user = await container.users.get_by_email("student2@demo.invalid")
    assert user is not None
    return user


# --------------------------------------------------------------------------- helpers


def make_text_pdf(text: str) -> bytes:
    """Single-page PDF whose text layer is natively extractable (no OCR needed)."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    lines = text.replace("\r\n", "\n").split("\n")
    escaped = [ln.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)") for ln in lines]
    content = "BT /F1 11 Tf 14 TL 56 780 Td " + " ".join(f"({ln}) Tj T*" for ln in escaped) + " ET"
    stream = DecodedStreamObject()
    stream.set_data(content.encode("latin-1", "replace"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_blank_pdf(pages: int = 1) -> bytes:
    """PDF with blank pages: no text layer, so native extraction reports needs_ocr."""
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=595, height=842)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_exam_payload(
    *,
    subject_id: str,
    class_id: str,
    opens_at: datetime,
    deadline_at: datetime,
    grievance_deadline_at: datetime,
    title: str = "PHY101 Test Exam",
    max_marks: float = 15.0,
) -> Any:
    from app.schemas.exam import ExamCreate, ExamPolicy

    return ExamCreate(
        subject_id=subject_id,
        class_id=class_id,
        title=title,
        exam_type="assignment",
        max_marks=max_marks,
        instructions="Answer all questions.",
        opens_at=opens_at,
        deadline_at=deadline_at,
        grievance_deadline_at=grievance_deadline_at,
        policy=ExamPolicy(rounding="nearest_0.5", passing_percentage=40.0),
    )


@pytest.fixture
def exam_payload_factory() -> Any:
    """Factory for valid ExamCreate payloads relative to a base time."""
    factory = make_exam_payload

    def _make(
        base: datetime,
        *,
        subject_id: str,
        class_id: str,
        open_in_hours: float = 1.0,
        deadline_in_hours: float = 3.0,
        grievance_in_hours: float = 27.0,
        title: str = "PHY101 Test Exam",
        max_marks: float = 15.0,
    ) -> Any:
        from datetime import timedelta

        return factory(
            subject_id=subject_id,
            class_id=class_id,
            opens_at=base + timedelta(hours=open_in_hours),
            deadline_at=base + timedelta(hours=deadline_in_hours),
            grievance_deadline_at=base + timedelta(hours=grievance_in_hours),
            title=title,
            max_marks=max_marks,
        )

    return _make


def assert_no_secrets(text: str, settings: Settings) -> None:
    """Fail if any configured secret value leaks into `text`."""
    for attr in ("jwt_secret_key", "langsmith_api_key", "langfuse_secret_key", "gemini_api_key", "groq_api_key"):
        raw = getattr(settings, attr, None)
        if raw is None:
            continue
        value = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)
        if value and value in text:
            raise AssertionError(f"secret value for {attr} leaked into output")
