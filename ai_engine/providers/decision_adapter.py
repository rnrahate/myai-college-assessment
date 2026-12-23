"""Gemini Decision 2 adapter using the official google-genai Decisions API.

Verified request/response schema: https://ai.google.dev/gemini-api/docs/decisions-api
- questions map: {key: {type: noul|choice|score, instructions, criteria?}}
- returns calibrated probabilities, zero output tokens.
Model IDs and availability were verified on 2026-12-22. Live execution has NOT
been verified with real credentials in this workspace (reported honestly by
scripts/verify_providers.py).
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from ai_engine.providers.base import AdapterRequest, AdapterResponse, ProviderAdapter
from app.core.exceptions import ProviderPermanentError, ProviderTransientError


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(exclude_none=True)
        except Exception:
            pass
    out: dict[str, Any] = {}
    for field in ("type", "noul", "choice", "probabilities", "score", "legend", "confidence"):
        if hasattr(obj, field):
            out[field] = getattr(obj, field)
    return out


class GeminiDecisionAdapter(ProviderAdapter):
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        return self._client

    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        payload = request.payload
        text_input = payload.get("input", "")
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise ProviderPermanentError("Decision payload requires a non-empty questions map.", provider="gemini")
        content: Any
        if request.media:
            blocks: list[dict[str, Any]] = []
            if text_input:
                blocks.append({"type": "text", "text": str(text_input) + "\n"})
            for m in request.media:
                content_block = m.to_content_block()
                blocks.append({"type": m.kind(), **content_block})
            content = blocks
        else:
            content = str(text_input)
        client = self._get_client()
        started = time.perf_counter()
        try:
            result = await client.aio.decisions.create(
                model=request.model.model_id,
                input=content,
                questions=questions,
            )
        except Exception as exc:  # classified by the gateway
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            message = str(exc)[:400]
            if status and int(status) == 400:
                raise ProviderPermanentError(message, provider="gemini", status=400) from exc
            if status and int(status) in (401, 403):
                from app.core.exceptions import ProviderAuthError

                raise ProviderAuthError(message, provider="gemini", status=int(status)) from exc
            raise ProviderTransientError(message, provider="gemini", status=int(status) if status else None) from exc
        latency_ms = int((time.perf_counter() - started) * 1000)
        answers_raw = getattr(result, "answers", None)
        if answers_raw is None and isinstance(result, dict):
            answers_raw = result.get("answers")
        answers: dict[str, Any] = {}
        if isinstance(answers_raw, dict):
            answers = {k: _as_dict(v) for k, v in answers_raw.items()}
        else:
            try:
                answers = {k: _as_dict(v) for k, v in dict(answers_raw).items()}
            except Exception:
                answers = {}
        usage = getattr(result, "usage", None)
        if usage is None and isinstance(result, dict):
            usage = result.get("usage")
        input_tokens = 0
        output_tokens = 0
        if usage is not None:
            input_tokens = int(getattr(usage, "total_input_tokens", 0) or (usage.get("total_input_tokens", 0) if isinstance(usage, dict) else 0))
            output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)
        return AdapterResponse(
            output={"answers": answers},
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            meta={"api": "decisions", "answer_count": len(answers)},
        )

    async def aclose(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aio.aclose()
            self._client = None
