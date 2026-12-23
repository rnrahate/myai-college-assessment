"""Centralised provider gateway.

Every model/tool call in the agentic system passes through this gateway, which
enforces: registry approval status, explicit live/paid switches, credential
presence, rate limits, budget caps, circuit breakers, classified retries,
modality-aware fallback, typed output validation, usage ledger records and
explicit offline-fixture labelling.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from ai_engine.providers.base import AdapterRequest, AdapterResponse, MediaBlock, ProviderAdapter
from ai_engine.providers.circuit_breaker import CircuitBreaker
from ai_engine.providers.decision_adapter import GeminiDecisionAdapter
from ai_engine.providers.fixture_provider import FixtureProvider
from ai_engine.providers.gemini_adapter import GeminiGenerateAdapter
from ai_engine.providers.groq_adapter import GroqAdapter
from ai_engine.providers.registry import ModelSpec, Registry
from ai_engine.providers.retry_policy import backoff_seconds, is_retryable
from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    BudgetExceededError,
    PolicyBlockedError,
    ProviderError,
    ProviderPermanentError,
    ProviderSchemaError,
    ProviderTransientError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

_CREDENTIAL_FIELDS = {
    "GEMINI_API_KEY": "gemini_api_key",
    "GROQ_API_KEY": "groq_api_key",
    "PADDLEOCR_ACCESS_TOKEN": "paddleocr_access_token",
    "PADDLEOCR_API_KEY": "paddleocr_access_token",
    "MODELBEST_API_KEY": "modelbest_api_key",
    "TAVILY_API_KEY": "tavily_api_key",
    "OPTIONAL_FALLBACK_API_KEY": "optional_fallback_api_key",
}


@dataclass
class AIRequest:
    task: str
    payload: dict[str, Any]
    media: list[MediaBlock] = field(default_factory=list)
    response_model: type[BaseModel] | None = None
    org_id: str | None = None
    exam_id: str | None = None
    job_id: str | None = None
    submission_id: str | None = None
    question_no: str | None = None
    system_prompt: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    timeout_seconds: float | None = None


@dataclass
class AIResult:
    output: dict[str, Any]
    provider: str
    model_key: str
    model_id: str
    mode: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    confidence: float | None = None
    fallback_from: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_fixture(self) -> bool:
        return self.mode == "offline_fixture"

    def provider_metadata(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "mode": self.mode,
            "fallback_from": self.fallback_from,
            "latency_ms": self.latency_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


class ProviderGateway:
    def __init__(
        self,
        *,
        settings: Settings,
        registry: Registry,
        usage_repo: Any | None = None,
        adapters: dict[str, ProviderAdapter] | None = None,
        fixture_provider: FixtureProvider | None = None,
        sleep: Callable[[float], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.usage_repo = usage_repo
        self.fixture = fixture_provider or FixtureProvider()
        self._adapters: dict[str, ProviderAdapter] = dict(adapters or {})
        self._sleep = sleep or asyncio.sleep
        self._clock = clock or (lambda: datetime.now(UTC))
        rb = registry.data.retry.get("circuit_breaker", {})
        self.breaker = CircuitBreaker(
            failure_threshold=int(rb.get("failure_threshold", 5)),
            reset_seconds=float(rb.get("reset_seconds", 60)),
        )
        self._rate_state: dict[str, dict[str, Any]] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._max_concurrency = 4

    # ------------------------------------------------------------------ helpers
    def _credential(self, model: ModelSpec) -> str:
        pspec = self.registry.providers.get(model.provider)
        env_name = (pspec.credential_env if pspec else None) or model.credential_var
        if not env_name:
            return ""
        field_name = _CREDENTIAL_FIELDS.get(env_name)
        if not field_name:
            return ""
        val = getattr(self.settings, field_name, None)
        if val is None:
            return ""
        return val.get_secret_value() if hasattr(val, "get_secret_value") else str(val)

    def _adapter_for(self, model: ModelSpec) -> ProviderAdapter | None:
        if model.model_id in self._adapters:
            return self._adapters[model.model_id]
        if model.key in self._adapters:
            return self._adapters[model.key]
        api_key = self._credential(model)
        if not api_key:
            return None
        if model.api == "decisions":
            adapter: ProviderAdapter = GeminiDecisionAdapter(api_key)
        elif model.api == "generate_content":
            adapter = GeminiGenerateAdapter(api_key)
        elif model.api == "chat_completions":
            adapter = GroqAdapter(api_key)
        else:
            return None
        self._adapters[model.model_id] = adapter
        return adapter

    def _estimate_tokens(self, payload: dict[str, Any]) -> int:
        try:
            text = json.dumps(payload, default=str)
        except Exception:
            text = str(payload)
        return max(1, len(text) // 4)

    def _estimate_cost(self, model: ModelSpec, input_tokens: int, output_tokens: int) -> float:
        pricing = model.paid_pricing_usd_per_1m or {}
        cost = input_tokens / 1_000_000 * float(pricing.get("input", 0.0)) + output_tokens / 1_000_000 * float(pricing.get("output", 0.0))
        return round(cost, 8)

    def _rate_allow(self, model: ModelSpec, estimated_tokens: int, now: datetime) -> tuple[bool, str]:
        limits = self.registry.rate_limit(model.model_id)
        rpm = int(limits.get("rpm", 0) or 0)
        tpm = int(limits.get("tpm", 0) or 0)
        rpd = int(limits.get("daily_requests", 0) or 0)
        day = now.strftime("%Y-%m-%d")
        minute = int(now.timestamp() // 60)
        state = self._rate_state.get(model.model_id)
        if state is None or state["day"] != day:
            state = {"day": day, "day_count": 0, "minute": minute, "rpm_count": 0, "tpm_count": 0}
            self._rate_state[model.model_id] = state
        if state["minute"] != minute:
            state["minute"] = minute
            state["rpm_count"] = 0
            state["tpm_count"] = 0
        if rpd and state["day_count"] >= rpd:
            return False, "daily_request_limit"
        if rpm and state["rpm_count"] >= rpm:
            return False, "rpm_limit"
        if tpm and state["tpm_count"] + estimated_tokens > tpm:
            return False, "tpm_limit"
        state["day_count"] += 1
        state["rpm_count"] += 1
        state["tpm_count"] += estimated_tokens
        return True, "ok"

    async def _budget_allow(self, model: ModelSpec, estimated_cost: float, request: AIRequest) -> tuple[bool, str]:
        if self.usage_repo is None:
            return True, "no_ledger"
        max_job = self.registry.budget("max_paid_cost_per_job_usd", 0.0)
        max_submission = self.registry.budget("max_paid_cost_per_submission_usd", 0.0)
        max_exam = self.registry.budget("max_paid_cost_per_exam_usd", 0.0)
        if request.job_id:
            spent = await self.usage_repo.estimated_cost(job_id=request.job_id)
            if spent + estimated_cost > max_job:
                return False, "job_budget_exceeded"
            calls = await self.usage_repo.count_job_calls(request.job_id)
            if calls >= int(self.registry.limit("max_model_calls_per_job", 30)):
                return False, "job_call_budget_exceeded"
        if request.exam_id:
            spent_exam = await self.usage_repo.estimated_cost(exam_id=request.exam_id)
            if spent_exam + estimated_cost > max_exam:
                return False, "exam_budget_exceeded"
        if max_submission and request.submission_id:
            entries = await self.usage_repo.find_many({"submission_id": request.submission_id}, limit=500)
            spent_sub = sum(float(e.get("estimated_cost_usd") or 0.0) for e in entries)
            if spent_sub + estimated_cost > max_submission:
                return False, "submission_budget_exceeded"
        return True, "ok"

    async def record_usage(
        self,
        *,
        request: AIRequest,
        model: ModelSpec | None,
        provider: str,
        model_key: str,
        model_id: str,
        mode: str,
        status: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int = 0,
        estimated_cost_usd: float = 0.0,
        attempt: int = 1,
        error_code: str | None = None,
        fallback_from: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.usage_repo is None:
            return
        entry = {
            "org_id": request.org_id,
            "exam_id": request.exam_id,
            "job_id": request.job_id,
            "submission_id": request.submission_id,
            "question_no": request.question_no,
            "provider": provider,
            "model_key": model_key,
            "model_id": model_id,
            "task": request.task,
            "mode": mode,
            "status": status,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "pages": 0,
            "estimated_cost_usd": estimated_cost_usd,
            "latency_ms": latency_ms,
            "attempt": attempt,
            "error_code": error_code,
            "fallback_from": fallback_from,
            "created_at": self._clock(),
            **(extra or {}),
        }
        try:
            await self.usage_repo.record(entry)
        except Exception as exc:  # ledger failure must not silently corrupt results; log error
            logger.error("usage_ledger_write_failed", exc_type=type(exc).__name__)

    async def execute(self, request: AIRequest) -> AIResult:
        settings = self.settings
        # ------------------------------------------------------------------ offline fixtures
        if settings.ai_mode == "offline_fixture":
            if settings.is_production and not settings.allow_offline_fixtures_in_production:
                raise PolicyBlockedError(
                    "Offline fixture providers are blocked in production. Configure approved live providers.",
                    code="POLICY_BLOCKED",
                )
            adapter_request = AdapterRequest(
                model=ModelSpec(key="fixture", provider="fixture", model_id="offline-fixture", tasks=[request.task]),
                task=request.task,
                payload=request.payload,
                media=request.media,
            )
            resp = await self.fixture.execute(adapter_request)
            output = self._validate_output(resp.output, request.response_model, "fixture", request.task)
            await self.record_usage(
                request=request,
                model=None,
                provider="fixture",
                model_key="fixture",
                model_id="offline-fixture",
                mode="offline_fixture",
                status="success",
                prompt_tokens=resp.input_tokens,
                completion_tokens=0,
                latency_ms=resp.latency_ms,
                estimated_cost_usd=0.0,
                extra={"fixture_label": "deterministic_offline_fixture"},
            )
            return AIResult(
                output=output,
                provider="fixture",
                model_key="fixture",
                model_id="offline-fixture",
                mode="offline_fixture",
                input_tokens=resp.input_tokens,
                output_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=resp.latency_ms,
                confidence=resp.confidence,
                meta={"mode": "offline_fixture", "task": request.task},
            )

        # ------------------------------------------------------------------ live gated path
        if not settings.allow_live_ai_calls:
            raise PolicyBlockedError(
                "Live AI calls are disabled (ALLOW_LIVE_AI_CALLS=false).",
                details={"task": request.task},
            )
        if not settings.allow_real_student_data and request.payload.get("contains_real_student_data"):
            raise PolicyBlockedError("Real student data processing is not authorized (ALLOW_REAL_STUDENT_DATA=false).")
        policy = self.registry.route(request.task)
        if not policy.enabled:
            raise PolicyBlockedError(f"Task '{request.task}' is disabled by execution policy.")
        max_depth = int(self.registry.limit("max_fallback_depth", 2))
        candidates = self.registry.chain_for(request.task)[: 1 + max_depth]
        if not candidates:
            raise ProviderPermanentError(f"No models configured for task {request.task}.")

        attempts: list[dict[str, Any]] = []
        last_error: Exception | None = None
        primary_key: str | None = None
        blocked_reasons: list[str] = []
        now = self._clock()
        for idx, model in enumerate(candidates):
            if primary_key is None:
                primary_key = model.key
            fallback_from = None if model.key == primary_key else primary_key
            attempt_record: dict[str, Any] = {"model_key": model.key, "model_id": model.model_id, "attempt": idx + 1}
            skip_reason: str | None = None
            if not model.approved:
                skip_reason = "not_approved"
            elif model.has_paid_pricing and not settings.allow_paid_ai_calls:
                # Free-only enforcement cannot be guaranteed client-side (account billing state unknown).
                skip_reason = "paid_calls_not_authorized"
            elif model.credential_var and not self._credential(model):
                skip_reason = "credential_not_configured"
            elif self._adapter_for(model) is None:
                skip_reason = "adapter_unavailable"
            elif self.breaker.is_open(model.model_id):
                skip_reason = "circuit_open"

            estimated_input = self._estimate_tokens(request.payload)
            if skip_reason is None:
                allowed, reason = self._rate_allow(model, estimated_input, now)
                if not allowed:
                    skip_reason = reason
            est_cost = self._estimate_cost(model, estimated_input, request.max_output_tokens or 500)
            if skip_reason is None and model.has_paid_pricing:
                ok, reason = await self._budget_allow(model, est_cost, request)
                if not ok:
                    if reason.endswith("budget_exceeded") or reason.endswith("call_budget_exceeded"):
                        raise BudgetExceededError(f"AI budget cap reached: {reason}", details={"reason": reason, "model": model.key})
                    skip_reason = reason
            if skip_reason is not None:
                attempt_record["skipped"] = skip_reason
                attempts.append(attempt_record)
                blocked_reasons.append(skip_reason)
                await self.record_usage(
                    request=request, model=model, provider=model.provider, model_key=model.key, model_id=model.model_id,
                    mode="live", status="skipped", error_code=skip_reason, attempt=idx + 1, fallback_from=fallback_from,
                )
                continue

            adapter = self._adapter_for(model)
            assert adapter is not None
            pspec = self.registry.providers.get(model.provider)
            max_retries = int(pspec.max_retries if pspec else 1)
            max_retries = min(max_retries, int(self.registry.limit("max_retries_per_call", 2)))
            timeout = request.timeout_seconds or (pspec.timeout_seconds if pspec else 60.0)
            sem = self._semaphores.setdefault(model.model_id, asyncio.Semaphore(self._max_concurrency))
            adapter_request = AdapterRequest(
                model=model,
                task=request.task,
                payload=request.payload,
                media=request.media,
                timeout_seconds=timeout,
                system_prompt=request.system_prompt,
                max_output_tokens=request.max_output_tokens,
                temperature=request.temperature,
            )
            for retry_index in range(max_retries + 1):
                try:
                    async with sem:
                        resp: AdapterResponse = await asyncio.wait_for(adapter.execute(adapter_request), timeout=timeout + 5)
                    output = self._validate_output(resp.output, request.response_model, model.provider, request.task)
                    input_tokens = resp.input_tokens or estimated_input
                    output_tokens = resp.output_tokens
                    cost = self._estimate_cost(model, input_tokens, output_tokens)
                    self.breaker.record_success(model.model_id)
                    await self.record_usage(
                        request=request, model=model, provider=model.provider, model_key=model.key, model_id=model.model_id,
                        mode="live", status="success", prompt_tokens=input_tokens, completion_tokens=output_tokens,
                        latency_ms=resp.latency_ms, estimated_cost_usd=cost, attempt=idx + 1, fallback_from=fallback_from,
                        extra={"retry_index": retry_index},
                    )
                    attempt_record["status"] = "success"
                    attempts.append(attempt_record)
                    return AIResult(
                        output=output,
                        provider=model.provider,
                        model_key=model.key,
                        model_id=model.model_id,
                        mode="live",
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        estimated_cost_usd=cost,
                        latency_ms=resp.latency_ms,
                        confidence=resp.confidence,
                        fallback_from=fallback_from,
                        attempts=attempts,
                        meta=resp.meta,
                    )
                except Exception as exc:
                    last_error = exc
                    err_code = exc.code if isinstance(exc, AppError) else type(exc).__name__
                    retryable = is_retryable(exc)
                    await self.record_usage(
                        request=request, model=model, provider=model.provider, model_key=model.key, model_id=model.model_id,
                        mode="live", status="error", latency_ms=0, attempt=idx + 1, error_code=err_code,
                        fallback_from=fallback_from, extra={"retry_index": retry_index, "retryable": retryable},
                    )
                    if not retryable:
                        break
                    self.breaker.record_failure(model.model_id)
                    if retry_index < max_retries:
                        await self._sleep(backoff_seconds(retry_index + 1, base=float(self.registry.data.retry.get("base_delay_seconds", 1.0)), max_delay=float(self.registry.data.retry.get("max_delay_seconds", 20.0))))
                        continue
                    break
            attempt_record["status"] = "failed"
            attempt_record["error"] = last_error.code if isinstance(last_error, AppError) else type(last_error).__name__
            attempts.append(attempt_record)
            # Permanent malformed-input errors must not cascade to other providers.
            if isinstance(last_error, ProviderPermanentError) and not isinstance(last_error, ProviderSchemaError):
                raise last_error

        policy_blockers = {"not_approved", "paid_calls_not_authorized", "credential_not_configured", "adapter_unavailable"}
        if all(r.get("skipped") for r in attempts) and blocked_reasons and all(r in policy_blockers for r in blocked_reasons):
            raise PolicyBlockedError(
                "No authorized live model is available for this task.",
                details={"task": request.task, "skipped": attempts},
            )
        if last_error is not None:
            if isinstance(last_error, ProviderError):
                raise last_error
            raise ProviderTransientError(str(last_error)[:300], provider="gateway") from last_error
        raise ProviderTransientError(f"All providers unavailable for task {request.task}.", provider="gateway")

    def _validate_output(self, output: dict[str, Any], response_model: type[BaseModel] | None, provider: str, task: str) -> dict[str, Any]:
        if response_model is None:
            return output
        try:
            model = response_model.model_validate(output)
        except ValidationError as exc:
            raise ProviderSchemaError(
                f"Provider output failed schema validation for task {task}.",
                provider=provider,
            ) from exc
        return model.model_dump()

    async def aclose(self) -> None:
        for adapter in self._adapters.values():
            with contextlib.suppress(Exception):
                await adapter.aclose()
        self._adapters.clear()
