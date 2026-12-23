"""Gemini generative adapter (google-genai) for formatting and conditional vision tasks."""

from __future__ import annotations

import base64
import contextlib
import json
import time
from typing import Any

from ai_engine.providers.base import AdapterRequest, AdapterResponse, ProviderAdapter
from app.core.exceptions import ProviderPermanentError, ProviderSchemaError, ProviderTransientError


class GeminiGenerateAdapter(ProviderAdapter):
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        from google.genai import types

        payload = request.payload
        prompt = payload.get("user_prompt") or payload.get("prompt") or json.dumps(payload.get("input", payload), ensure_ascii=False)
        system_prompt = request.system_prompt or payload.get("system_prompt")
        parts: list[Any] = [types.Part.from_text(text=str(prompt))]
        for m in request.media:
            if m.data_b64:
                parts.append(types.Part.from_bytes(data=base64.b64decode(m.data_b64), mime_type=m.mime_type))
            elif m.uri:
                parts.append(types.Part.from_uri(file_uri=m.uri, mime_type=m.mime_type))
        config_kwargs: dict[str, Any] = {"response_mime_type": "application/json"}
        if system_prompt:
            config_kwargs["system_instruction"] = str(system_prompt)
        if request.temperature is not None:
            config_kwargs["temperature"] = request.temperature
        if request.max_output_tokens:
            config_kwargs["max_output_tokens"] = request.max_output_tokens
        config = types.GenerateContentConfig(**config_kwargs)
        client = self._get_client()
        started = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=request.model.model_id,
                contents=parts if len(parts) > 1 else parts[0],
                config=config,
            )
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            message = str(exc)[:400]
            if status == 400:
                raise ProviderPermanentError(message, provider="gemini", status=400) from exc
            if status in (401, 403):
                from app.core.exceptions import ProviderAuthError

                raise ProviderAuthError(message, provider="gemini", status=int(status)) from exc
            if status == 429:
                from app.core.exceptions import QuotaExceededError

                raise QuotaExceededError(message, provider="gemini", status=429) from exc
            raise ProviderTransientError(message, provider="gemini", status=status) from exc
        latency_ms = int((time.perf_counter() - started) * 1000)
        text = getattr(response, "text", None) or ""
        if not text.strip():
            raise ProviderSchemaError("Gemini returned empty content.", provider="gemini")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                raise ProviderSchemaError("Gemini output was not a JSON object.", provider="gemini") from None
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise ProviderSchemaError("Gemini output was not valid JSON.", provider="gemini") from exc
        if not isinstance(parsed, dict):
            raise ProviderSchemaError("Gemini output JSON was not an object.", provider="gemini")
        usage = getattr(response, "usage_metadata", None)
        return AdapterResponse(
            output={"json": parsed, "text": text},
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            latency_ms=latency_ms,
            meta={"api": "generate_content"},
        )

    async def aclose(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aio.aclose()
            self._client = None
