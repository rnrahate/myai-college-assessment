"""Adaptive 2-tier OCR gateway: PaddleOCR-VL primary, MiniCPM-OCR fallback.

Rules enforced here:
- Offline mode uses deterministic fixtures registered by file SHA-256 (explicitly
  labelled `offline_fixture`); missing fixtures leave the page unresolved.
- Live mode requires ALLOW_LIVE_AI_CALLS and configured credentials. Providers are tried
  strictly in `OCR_PROVIDER_ORDER` (default: `paddleocr,minicpm`). Both providers are
  NEVER called by default — fallback triggers only on error, timeout, quota/429,
  empty/invalid response, or low extraction quality.
- Only transient errors are retried (exponential backoff with jitter). Auth errors (401/403),
  quota/429, schema errors and permanent 4xx errors skip retries and fall back immediately.
- Per-provider circuit breakers protect against repeated outages.
- Remote async job IDs (PaddleOCR and MiniCPM PDF jobs) are persisted via the artifact
  tracker so worker crashes/retries resume polling instead of submitting duplicates.
- Billing units are kept strictly independent: PaddleOCR (quota-based), MiniCPM (ModelBest
  platform credits != USD).
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from dataclasses import dataclass, field
from typing import Any

from ai_engine.providers.circuit_breaker import CircuitBreaker
from ai_engine.providers.retry_policy import backoff_seconds, is_retryable
from ai_engine.tools.minicpm_ocr import MiniCPMOCRAdapter
from ai_engine.tools.paddle_ocr import PaddleOCRAdapter
from app.core.exceptions import AppError, PolicyBlockedError, ProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

_FIXTURES: dict[str, dict[str, Any]] = {}

_PROVIDER_LABELS = {
    "paddleocr": "paddleocr_hosted",
    "paddle": "paddleocr_hosted",
    "minicpm": "modelbest",
    "modelbest": "modelbest",
}

_PROVIDER_DISPLAY = {
    "paddleocr_hosted": "PaddleOCR-VL",
    "modelbest": "MiniCPM-OCR",
}

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def register_ocr_fixture(sha256: str, fixture: dict[str, Any]) -> None:
    _FIXTURES[sha256] = fixture


def clear_ocr_fixtures() -> None:
    _FIXTURES.clear()


def get_ocr_fixture(sha256: str) -> dict[str, Any] | None:
    return _FIXTURES.get(sha256)


def parse_provider_order(raw: str | None) -> list[str]:
    """Normalize OCR_PROVIDER_ORDER into canonical keys: paddleocr, minicpm."""
    items = [p.strip().lower() for p in (raw or "paddleocr,minicpm").split(",") if p.strip()]
    out: list[str] = []
    aliases = {
        "paddleocr": "paddleocr",
        "paddle": "paddleocr",
        "paddleocr_hosted": "paddleocr",
        "minicpm": "minicpm",
        "modelbest": "minicpm",
    }
    for item in items:
        canon = aliases.get(item)
        if canon and canon not in out:
            out.append(canon)
    return out or ["paddleocr", "minicpm"]


def validate_ocr_quality(
    text: str,
    confidence: float | None,
    *,
    confidence_threshold: float = 0.85,
    min_chars: int = 3,
) -> tuple[bool, str]:
    """Return (passed, reason) for an extracted OCR page payload."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "empty_text"
    if len(cleaned) < min_chars:
        return False, "text_too_short"
    bad_chars = len(_CONTROL_CHAR_RE.findall(cleaned))
    if bad_chars > max(2, int(len(cleaned) * 0.1)):
        return False, "corrupted_text"
    if confidence is not None and float(confidence) < float(confidence_threshold):
        return False, f"low_confidence({float(confidence):.2f}<{float(confidence_threshold):.2f})"
    return True, "ok"


@dataclass
class OcrAttempt:
    provider: str
    status: str  # success | failed | skipped
    error: str = ""
    fallback_reason: str = ""
    remote_job_id: str | None = None
    latency_ms: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    credits_used: float = 0.0
    estimated_cost_usd: float | None = None
    billing_unit: str = "quota"


@dataclass
class OcrOutcome:
    page_no: int
    resolved: bool
    text: str = ""
    provider: str | None = None
    mode: str = "offline_fixture"
    fallback_used: bool = False
    fallback_reason: str = ""
    attempts: list[OcrAttempt] = field(default_factory=list)
    confidence: float | None = None
    unresolved_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    credits_used: float = 0.0
    estimated_cost_usd: float | None = None
    latency_ms: int = 0


class OcrGateway:
    def __init__(
        self,
        settings: Any,
        *,
        tracker: Any | None = None,
        sleep=asyncio.sleep,
        paddle_adapter: Any | None = None,
        minicpm_adapter: Any | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.tracker = tracker
        self._sleep = sleep
        self._paddle_override = paddle_adapter
        self._minicpm_override = minicpm_adapter
        self.circuit_breaker = circuit_breaker or CircuitBreaker(failure_threshold=5, reset_seconds=60.0)

    def health_snapshot(self) -> dict[str, Any]:
        """Return non-secret health and configuration state for each OCR provider."""
        s = self.settings
        return {
            "provider_order": parse_provider_order(getattr(s, "ocr_provider_order", None)),
            "providers": {
                "paddleocr_hosted": {
                    "configured": bool(s.paddleocr_access_token.get_secret_value()) or self._paddle_override is not None,
                    "circuit_state": self.circuit_breaker.state("paddleocr_hosted"),
                    "billing_unit": "quota",
                },
                "modelbest": {
                    "configured": bool(s.modelbest_api_key.get_secret_value()) or self._minicpm_override is not None,
                    "enabled": bool(getattr(s, "modelbest_ocr_enabled", True)),
                    "circuit_state": self.circuit_breaker.state("modelbest"),
                    "billing_unit": "credits",
                },
            },
        }

    # ------------------------------------------------------------------ fixtures
    async def _offline(self, *, page_no: int, sha256: str) -> OcrOutcome:
        fixture = get_ocr_fixture(sha256)
        if fixture is None:
            return OcrOutcome(
                page_no=page_no,
                resolved=False,
                mode="offline_fixture",
                unresolved_reason="No labelled offline OCR fixture is registered for this file/page.",
            )
        pages = fixture.get("pages") or {}
        page_fix = pages.get(str(page_no)) or pages.get(page_no)
        if page_fix is None:
            return OcrOutcome(
                page_no=page_no,
                resolved=False,
                mode="offline_fixture",
                unresolved_reason=f"No offline OCR fixture for page {page_no}.",
            )
        threshold = float(getattr(self.settings, "ocr_confidence_threshold", 0.85) or 0.85)
        tiers: list[tuple[str, dict[str, Any]]] = [
            ("fixture_paddleocr_vl", page_fix.get("primary") or {}),
        ]
        fallback = page_fix.get("fallback") or page_fix.get("first_fallback") or page_fix.get("minicpm")
        if fallback is not None:
            tiers.append(("fixture_minicpm_ocr", fallback or {}))

        attempts: list[OcrAttempt] = []
        last_reason = ""
        for idx, (label, spec) in enumerate(tiers):
            if spec and not spec.get("fail"):
                text = str(spec.get("text", "")).strip()
                conf = spec.get("confidence", 0.9 if idx == 0 else 0.85)
                ok, reason = validate_ocr_quality(text, conf, confidence_threshold=threshold)
                if ok:
                    attempts.append(OcrAttempt(provider=label, status="success"))
                    return OcrOutcome(
                        page_no=page_no,
                        resolved=True,
                        text=text,
                        provider=label,
                        mode="offline_fixture",
                        fallback_used=idx > 0,
                        fallback_reason=last_reason,
                        attempts=attempts,
                        confidence=conf,
                    )
                last_reason = reason
                attempts.append(OcrAttempt(provider=label, status="failed", error=reason, fallback_reason=reason))
            else:
                err = str(spec.get("error") or f"{label} unavailable")
                last_reason = err
                attempts.append(OcrAttempt(provider=label, status="failed", error=err, fallback_reason=err))
        return OcrOutcome(
            page_no=page_no,
            resolved=False,
            mode="offline_fixture",
            fallback_reason=last_reason,
            attempts=attempts,
            unresolved_reason="All labelled offline OCR fixtures failed for this page.",
        )

    # ------------------------------------------------------------------ tracker
    def _tracker_key(self, sha256: str, page_no: int, provider: str) -> str:
        return f"ocr_remote_job:{provider}:{sha256}:{page_no}"

    async def _get_saved_job(self, key: str) -> str | None:
        if self.tracker is None:
            return None
        try:
            rec = await self.tracker.get_ocr_job(key)
            return rec.get("remote_job_id") if rec else None
        except Exception:
            return None

    async def _save_job(self, key: str, value: dict[str, Any]) -> None:
        if self.tracker is None:
            return
        try:
            await self.tracker.save_ocr_job(key, value)
        except Exception as exc:
            logger.warning("ocr_job_tracker_write_failed", exc_type=type(exc).__name__)

    # ------------------------------------------------------------------ adapters
    def _paddle(self) -> PaddleOCRAdapter:
        if self._paddle_override is not None:
            return self._paddle_override
        s = self.settings
        timeout = float(getattr(s, "ocr_request_timeout_seconds", 120.0) or 120.0)
        return PaddleOCRAdapter(
            token=s.paddleocr_access_token.get_secret_value(),
            base_url=s.paddleocr_api_url,
            model=s.paddleocr_model,
            timeout_seconds=timeout,
            sleep=self._sleep,
        )

    def _minicpm(self) -> MiniCPMOCRAdapter:
        if self._minicpm_override is not None:
            return self._minicpm_override
        s = self.settings
        timeout = float(getattr(s, "ocr_request_timeout_seconds", 120.0) or 120.0)
        return MiniCPMOCRAdapter(
            api_key=s.modelbest_api_key.get_secret_value(),
            base_url=s.modelbest_base_url,
            model=s.modelbest_ocr_model,
            timeout_seconds=timeout,
            input_credits_per_1m=float(getattr(s, "modelbest_input_credits_per_1m", 0.03) or 0.03),
            output_credits_per_1m=float(getattr(s, "modelbest_output_credits_per_1m", 0.03) or 0.03),
            sleep=self._sleep,
        )

    def _configured_providers(self) -> list[str]:
        s = self.settings
        order = parse_provider_order(getattr(s, "ocr_provider_order", None))
        enabled: list[str] = []
        for prov in order:
            if prov == "paddleocr":
                if self._paddle_override is not None or s.paddleocr_access_token.get_secret_value():
                    enabled.append(prov)
            elif prov == "minicpm":
                is_enabled = bool(getattr(s, "modelbest_ocr_enabled", True))
                if is_enabled and (self._minicpm_override is not None or s.modelbest_api_key.get_secret_value()):
                    enabled.append(prov)
        return enabled

    # ------------------------------------------------------------------ live
    async def _call_provider_once(
        self,
        *,
        prov: str,
        page_no: int,
        image_bytes: bytes,
        mime_type: str,
        filename: str,
        sha256: str,
    ) -> tuple[Any, str, str | None]:
        if prov == "paddleocr":
            adapter = self._paddle()
            key = self._tracker_key(sha256, page_no, adapter.provider)
            existing = await self._get_saved_job(key)

            def _on_created(job_id: str, _key: str = key, _provider: str = adapter.provider) -> None:
                with contextlib.suppress(RuntimeError):
                    asyncio.get_running_loop().create_task(
                        self._save_job(_key, {"remote_job_id": job_id, "provider": _provider, "page_no": page_no})
                    )

            result = await adapter.recognize_page(
                image_bytes=image_bytes,
                mime_type=mime_type,
                filename=filename,
                existing_job_id=existing,
                on_job_created=_on_created,
            )
            remote_job_id = (result.raw_meta or {}).get("remote_job_id") or existing
            return result, adapter.provider, str(remote_job_id) if remote_job_id else None

        adapter_m = self._minicpm()
        key = self._tracker_key(sha256, page_no, adapter_m.provider)
        existing = await self._get_saved_job(key)

        def _on_created_m(job_id: str, _key: str = key, _provider: str = adapter_m.provider) -> None:
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(
                    self._save_job(_key, {"remote_job_id": job_id, "provider": _provider, "page_no": page_no})
                )

        result = await adapter_m.recognize_page(
            image_bytes=image_bytes,
            mime_type=mime_type,
            filename=filename,
            existing_job_id=existing,
            on_job_created=_on_created_m,
        )
        remote_job_id = (result.raw_meta or {}).get("remote_job_id") or existing
        return result, adapter_m.provider, str(remote_job_id) if remote_job_id else None

    async def _live(
        self,
        *,
        page_no: int,
        image_bytes: bytes,
        mime_type: str,
        filename: str,
        sha256: str,
    ) -> OcrOutcome:
        s = self.settings
        if not s.allow_live_ai_calls:
            raise PolicyBlockedError(
                "Live OCR is disabled (ALLOW_LIVE_AI_CALLS=false). Use offline labelled fixtures or enable live calls."
            )
        providers = self._configured_providers()
        if not providers:
            return OcrOutcome(
                page_no=page_no,
                resolved=False,
                mode="live",
                unresolved_reason="No hosted OCR credentials configured (PADDLEOCR_ACCESS_TOKEN, MODELBEST_API_KEY).",
            )

        max_providers = min(
            int(getattr(s, "ocr_max_provider_attempts", 2) or 2),
            int(getattr(s, "max_ocr_providers_per_region", 2) or 2),
        )
        max_retries = max(0, int(getattr(s, "ocr_max_retries_per_provider", 2) or 0))
        conf_threshold = float(getattr(s, "ocr_confidence_threshold", 0.85) or 0.85)

        attempts: list[OcrAttempt] = []
        total_in = 0
        total_out = 0
        total_credits = 0.0
        total_usd: float | None = None
        total_latency_ms = 0
        last_fallback_reason = ""
        best_low_quality: tuple[Any, str, str | None, float | None, str] | None = None

        for idx, prov in enumerate(providers[:max_providers]):
            provider_label = _PROVIDER_LABELS.get(prov, prov)
            if self.circuit_breaker.is_open(provider_label):
                last_fallback_reason = "circuit_open"
                attempts.append(
                    OcrAttempt(
                        provider=provider_label,
                        status="skipped",
                        error="circuit_open",
                        fallback_reason="circuit_open",
                    )
                )
                logger.info("ocr_provider_skipped_circuit_open", provider=provider_label, page_no=page_no)
                continue

            started = asyncio.get_event_loop().time()
            retries_used = 0
            result = None
            remote_job_id: str | None = None
            last_err_code = ""
            billing_unit = "credits" if provider_label == "modelbest" else "quota"

            for attempt_num in range(1, max_retries + 2):
                try:
                    result, provider_label, remote_job_id = await self._call_provider_once(
                        prov=prov,
                        page_no=page_no,
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                        filename=filename,
                        sha256=sha256,
                    )
                    self.circuit_breaker.record_success(provider_label)
                    break
                except (ProviderError, AppError) as exc:
                    last_err_code = getattr(exc, "code", type(exc).__name__)
                    retryable = is_retryable(exc)
                    if retryable and attempt_num <= max_retries:
                        retries_used += 1
                        delay = backoff_seconds(attempt_num)
                        logger.info(
                            "ocr_provider_retrying",
                            provider=provider_label,
                            page_no=page_no,
                            attempt=attempt_num,
                            error=last_err_code,
                            delay_s=round(delay, 2),
                        )
                        await self._sleep(delay)
                        continue
                    self.circuit_breaker.record_failure(provider_label)
                    break
                except Exception as exc:
                    last_err_code = type(exc).__name__
                    self.circuit_breaker.record_failure(provider_label)
                    logger.warning("ocr_provider_unexpected_error", provider=provider_label, page_no=page_no, exc_type=last_err_code)
                    break

            elapsed_ms = int((asyncio.get_event_loop().time() - started) * 1000)
            total_latency_ms += elapsed_ms

            if result is None:
                last_fallback_reason = last_err_code or "provider_error"
                attempts.append(
                    OcrAttempt(
                        provider=provider_label,
                        status="failed",
                        error=last_fallback_reason,
                        fallback_reason=last_fallback_reason,
                        latency_ms=elapsed_ms,
                        retries=retries_used,
                        billing_unit=billing_unit,
                    )
                )
                continue

            meta = result.raw_meta if isinstance(result.raw_meta, dict) else {}
            in_tok = int(meta.get("input_tokens") or 0)
            out_tok = int(meta.get("output_tokens") or 0)
            credits = float(meta.get("credits_used") or 0.0)
            usd_val = meta.get("estimated_cost_usd")
            usd = float(usd_val) if isinstance(usd_val, (int, float)) else None

            total_in += in_tok
            total_out += out_tok
            total_credits += credits
            if usd is not None:
                total_usd = (total_usd or 0.0) + usd

            text = (result.text or "").strip()
            ok, quality_reason = validate_ocr_quality(
                text,
                result.confidence,
                confidence_threshold=conf_threshold,
            )
            if not ok:
                last_fallback_reason = quality_reason
                if text and best_low_quality is None:
                    best_low_quality = (result, provider_label, remote_job_id, result.confidence, quality_reason)
                attempts.append(
                    OcrAttempt(
                        provider=provider_label,
                        status="failed",
                        error=quality_reason,
                        fallback_reason=quality_reason,
                        remote_job_id=remote_job_id,
                        latency_ms=elapsed_ms,
                        retries=retries_used,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        credits_used=credits,
                        estimated_cost_usd=usd,
                        billing_unit=billing_unit,
                    )
                )
                logger.info(
                    "ocr_quality_validation_failed",
                    provider=provider_label,
                    display_name=_PROVIDER_DISPLAY.get(provider_label, provider_label),
                    page_no=page_no,
                    reason=quality_reason,
                )
                continue

            attempts.append(
                OcrAttempt(
                    provider=provider_label,
                    status="success",
                    fallback_reason=last_fallback_reason if idx > 0 else "",
                    remote_job_id=remote_job_id,
                    latency_ms=elapsed_ms,
                    retries=retries_used,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    credits_used=credits,
                    estimated_cost_usd=usd,
                    billing_unit=billing_unit,
                )
            )
            return OcrOutcome(
                page_no=page_no,
                resolved=True,
                text=text,
                provider=provider_label,
                mode="live",
                fallback_used=idx > 0 or bool(last_fallback_reason),
                fallback_reason=last_fallback_reason if idx > 0 or last_fallback_reason else "",
                attempts=attempts,
                confidence=result.confidence,
                input_tokens=total_in,
                output_tokens=total_out,
                credits_used=total_credits,
                estimated_cost_usd=total_usd,
                latency_ms=total_latency_ms,
            )

        if best_low_quality is not None:
            res_obj, prov_label, _, conf, q_reason = best_low_quality
            return OcrOutcome(
                page_no=page_no,
                resolved=True,
                text=str(res_obj.text).strip(),
                provider=prov_label,
                mode="live",
                fallback_used=len(attempts) > 1,
                fallback_reason=q_reason,
                attempts=attempts,
                confidence=conf,
                input_tokens=total_in,
                output_tokens=total_out,
                credits_used=total_credits,
                estimated_cost_usd=total_usd,
                latency_ms=total_latency_ms,
                unresolved_reason=f"Best OCR candidate had quality warning: {q_reason}",
            )

        return OcrOutcome(
            page_no=page_no,
            resolved=False,
            mode="live",
            fallback_reason=last_fallback_reason,
            attempts=attempts,
            input_tokens=total_in,
            output_tokens=total_out,
            credits_used=total_credits,
            estimated_cost_usd=total_usd,
            latency_ms=total_latency_ms,
            unresolved_reason="All configured OCR providers failed for this region.",
        )

    # ------------------------------------------------------------------ public
    async def ocr_page(
        self,
        *,
        page_no: int,
        image_bytes: bytes | None,
        mime_type: str = "image/png",
        filename: str = "page",
        sha256: str,
    ) -> OcrOutcome:
        if image_bytes is None:
            return OcrOutcome(
                page_no=page_no,
                resolved=False,
                mode="offline_fixture" if self.settings.ai_mode == "offline_fixture" else "live",
                unresolved_reason="No renderable page image is available for OCR (page has neither native text nor an extractable image).",
            )
        if self.settings.ai_mode == "offline_fixture":
            return await self._offline(page_no=page_no, sha256=sha256)
        return await self._live(
            page_no=page_no,
            image_bytes=image_bytes,
            mime_type=mime_type,
            filename=filename,
            sha256=sha256,
        )
