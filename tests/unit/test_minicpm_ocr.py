"""Automated tests for the 2-tier OCR pipeline (PaddleOCR -> MiniCPM).

All provider calls are mocked; no live network requests or real credentials are used.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from ai_engine.providers.circuit_breaker import CircuitBreaker
from ai_engine.tools.minicpm_ocr import MiniCPMOCRAdapter, calculate_modelbest_credits
from ai_engine.tools.ocr_gateway import (
    OcrGateway,
    clear_ocr_fixtures,
    parse_provider_order,
    register_ocr_fixture,
    validate_ocr_quality,
)
from ai_engine.tools.paddle_ocr import OcrTextResult
from app.core.exceptions import (
    ProviderAuthError,
    ProviderTransientError,
    QuotaExceededError,
)


def _settings(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "ai_mode": "live",
        "allow_live_ai_calls": True,
        "paddleocr_access_token": SecretStr("fake-paddle"),
        "paddleocr_model": "PaddleOCR-VL-1.8",
        "paddleocr_api_url": "https://paddleocr.example/jobs",
        "modelbest_api_key": SecretStr("fake-modelbest"),
        "modelbest_base_url": "https://api.modelbest.ai/v1",
        "modelbest_ocr_model": "MiniCPM-OCR-1.0",
        "modelbest_ocr_enabled": True,
        "modelbest_input_credits_per_1m": 0.03,
        "modelbest_output_credits_per_1m": 0.03,
        "ocr_provider_order": "paddleocr,minicpm",
        "ocr_max_provider_attempts": 2,
        "ocr_max_retries_per_provider": 2,
        "ocr_request_timeout_seconds": 30.0,
        "ocr_confidence_threshold": 0.85,
        "max_ocr_providers_per_region": 2,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _StubAdapter:
    def __init__(self, provider: str, handler) -> None:
        self.provider = provider
        self._handler = handler
        self.calls = 0

    async def recognize_page(self, **kwargs: Any) -> OcrTextResult:
        self.calls += 1
        return await self._handler(self.calls, **kwargs)


class _MemoryTracker:
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    async def get_ocr_job(self, key: str) -> dict[str, Any] | None:
        return self.jobs.get(key)

    async def save_ocr_job(self, key: str, value: dict[str, Any]) -> None:
        self.jobs[key] = value


async def _noop_sleep(_: float) -> None:
    return None


def test_calculate_modelbest_credits() -> None:
    assert calculate_modelbest_credits(1_000_000, 1_000_000) == pytest.approx(0.06)
    assert calculate_modelbest_credits(500_000, 200_000) == pytest.approx(0.021)
    assert calculate_modelbest_credits(0, 0) == 0.0
    assert calculate_modelbest_credits(-10, 1_000_000) == pytest.approx(0.03)


def test_parse_provider_order() -> None:
    assert parse_provider_order("paddleocr,minicpm") == ["paddleocr", "minicpm"]
    assert parse_provider_order("modelbest, paddle, paddleocr") == ["minicpm", "paddleocr"]
    assert parse_provider_order("") == ["paddleocr", "minicpm"]


def test_validate_ocr_quality() -> None:
    assert validate_ocr_quality("Answer 1: Force equals mass times acceleration.", 0.92)[0] is True
    assert validate_ocr_quality("", 0.99) == (False, "empty_text")
    assert validate_ocr_quality("ab", 0.99) == (False, "text_too_short")
    ok, reason = validate_ocr_quality("Valid text here", 0.60, confidence_threshold=0.85)
    assert ok is False and "low_confidence" in reason


def test_minicpm_response_normalization() -> None:
    adapter = MiniCPMOCRAdapter(api_key="fake-key")
    result = adapter._build_result(
        {
            "id": "req-1",
            "model": "MiniCPM-OCR-1.0",
            "choices": [{"message": {"content": "E = mc^2"}}],
            "ocr": {"request_id": "ocr-req-1", "blocks": [{"label": "text"}]},
            "usage": {"input_tokens": 1000, "output_tokens": 500},
        }
    )
    assert result.text == "E = mc^2"
    assert result.raw_meta["credits_used"] == pytest.approx((1000 * 0.03 + 500 * 0.03) / 1_000_000)
    assert result.raw_meta["billing_unit"] == "credits"
    assert result.raw_meta["estimated_cost_usd"] is None
    assert result.raw_meta["block_count"] == 1


@pytest.mark.asyncio
async def test_primary_paddleocr_success_does_not_call_fallback() -> None:
    paddle = _StubAdapter("paddleocr_hosted", lambda n, **k: asyncio.sleep(0, OcrTextResult(text="Primary OCR text", confidence=0.95)))
    minicpm = _StubAdapter("modelbest", lambda n, **k: asyncio.sleep(0, OcrTextResult(text="Should not run")))

    gw = OcrGateway(_settings(), sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm)
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="abc")

    assert outcome.resolved is True
    assert outcome.provider == "paddleocr_hosted"
    assert outcome.fallback_used is False
    assert paddle.calls == 1
    assert minicpm.calls == 0


@pytest.mark.asyncio
async def test_paddle_fail_then_minicpm_success_tracks_credits() -> None:
    async def fail_paddle(n, **k):
        raise QuotaExceededError("429 quota exceeded", provider="paddleocr_hosted", status=429)

    async def ok_minicpm(n, **k):
        return OcrTextResult(
            text="MiniCPM extracted handwriting.",
            confidence=0.91,
            raw_meta={"input_tokens": 2000, "output_tokens": 500, "credits_used": 0.000075, "billing_unit": "credits"},
        )

    paddle = _StubAdapter("paddleocr_hosted", fail_paddle)
    minicpm = _StubAdapter("modelbest", ok_minicpm)

    gw = OcrGateway(_settings(), sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm)
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="abc")

    assert outcome.resolved is True
    assert outcome.provider == "modelbest"
    assert outcome.fallback_used is True
    assert outcome.credits_used == pytest.approx(0.000075)
    assert outcome.input_tokens == 2000
    assert outcome.output_tokens == 500
    assert paddle.calls == 1
    assert minicpm.calls == 1


@pytest.mark.asyncio
async def test_auth_error_skips_retries_and_falls_back() -> None:
    async def fail_auth(n, **k):
        raise ProviderAuthError("401 invalid key", provider="paddleocr_hosted", status=401)

    async def ok_minicpm(n, **k):
        return OcrTextResult(text="MiniCPM fallback result text.", confidence=0.90)

    paddle = _StubAdapter("paddleocr_hosted", fail_auth)
    minicpm = _StubAdapter("modelbest", ok_minicpm)

    gw = OcrGateway(_settings(), sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm)
    outcome = await gw.ocr_page(page_no=2, image_bytes=b"img", sha256="def")

    assert outcome.resolved is True
    assert outcome.provider == "modelbest"
    assert outcome.fallback_used is True
    assert paddle.calls == 1
    assert minicpm.calls == 1


@pytest.mark.asyncio
async def test_all_providers_fail_returns_unresolved() -> None:
    async def fail_transient(n, **k):
        raise ProviderTransientError("503 down", provider="paddleocr_hosted", status=503)

    paddle = _StubAdapter("paddleocr_hosted", fail_transient)
    minicpm = _StubAdapter("modelbest", fail_transient)

    gw = OcrGateway(
        _settings(ocr_max_retries_per_provider=1),
        sleep=_noop_sleep,
        paddle_adapter=paddle,
        minicpm_adapter=minicpm,
    )
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="ghi")

    assert outcome.resolved is False
    assert outcome.provider is None
    assert len(outcome.attempts) == 2
    assert paddle.calls == 2
    assert minicpm.calls == 2


@pytest.mark.asyncio
async def test_low_quality_triggers_fallback_to_minicpm() -> None:
    async def low_conf(n, **k):
        return OcrTextResult(text="blurry partial text", confidence=0.45)

    async def good_minicpm(n, **k):
        return OcrTextResult(text="Clean full answer extracted cleanly.", confidence=0.94)

    paddle = _StubAdapter("paddleocr_hosted", low_conf)
    minicpm = _StubAdapter("modelbest", good_minicpm)

    gw = OcrGateway(_settings(), sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm)
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="jkl")

    assert outcome.resolved is True
    assert outcome.provider == "modelbest"
    assert outcome.fallback_used is True
    assert "low_confidence" in outcome.fallback_reason


@pytest.mark.asyncio
async def test_circuit_breaker_skips_open_provider() -> None:
    cb = CircuitBreaker(failure_threshold=1, reset_seconds=60.0)
    cb.record_failure("paddleocr_hosted")
    assert cb.is_open("paddleocr_hosted") is True

    paddle = _StubAdapter("paddleocr_hosted", lambda n, **k: asyncio.sleep(0, OcrTextResult(text="Should skip")))
    minicpm = _StubAdapter("modelbest", lambda n, **k: asyncio.sleep(0, OcrTextResult(text="MiniCPM OK", confidence=0.92)))

    gw = OcrGateway(_settings(), sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm, circuit_breaker=cb)
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="mno")

    assert outcome.resolved is True
    assert outcome.provider == "modelbest"
    assert paddle.calls == 0
    assert outcome.attempts[0].status == "skipped"


@pytest.mark.asyncio
async def test_remote_job_id_restored_from_tracker() -> None:
    seen_existing: list[str | None] = []

    async def minicpm_handler(n, **kwargs):
        seen_existing.append(kwargs.get("existing_job_id"))
        return OcrTextResult(text="Resumed PDF text.", confidence=0.95, raw_meta={"remote_job_id": "job-xyz"})

    tracker = _MemoryTracker()
    await tracker.save_ocr_job("ocr_remote_job:modelbest:sha99:1", {"remote_job_id": "job-xyz"})

    paddle = _StubAdapter("paddleocr_hosted", lambda n, **k: (_ for _ in ()).throw(QuotaExceededError("429", provider="paddleocr_hosted", status=429)))
    minicpm = _StubAdapter("modelbest", minicpm_handler)

    gw = OcrGateway(_settings(), tracker=tracker, sleep=_noop_sleep, paddle_adapter=paddle, minicpm_adapter=minicpm)
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"%PDF-1.4", mime_type="application/pdf", filename="doc.pdf", sha256="sha99")

    assert outcome.resolved is True
    assert seen_existing == ["job-xyz"]


@pytest.mark.asyncio
async def test_offline_two_tier_fixture_fallback() -> None:
    clear_ocr_fixtures()
    register_ocr_fixture(
        "fix123",
        {
            "pages": {
                "1": {
                    "primary": {"fail": True, "error": "simulated_paddle_outage"},
                    "fallback": {"text": "Fixture MiniCPM output text.", "confidence": 0.91},
                }
            }
        },
    )
    gw = OcrGateway(_settings(ai_mode="offline_fixture", allow_live_ai_calls=False))
    outcome = await gw.ocr_page(page_no=1, image_bytes=b"img", sha256="fix123")
    clear_ocr_fixtures()

    assert outcome.resolved is True
    assert outcome.provider == "fixture_minicpm_ocr"
    assert outcome.fallback_used is True
