"""Hosted MiniCPM-OCR-1.0 adapter via the global ModelBest Document Parse API.

Verified against the authenticated ModelBest catalog (GET https://api.modelbest.ai/v1/models)
and official documentation (https://platform.modelbest.ai/console/docs/api/document-parse)
on 2026-12-22:
- Base URL: https://api.modelbest.ai/v1
- Model ID: MiniCPM-OCR-1.0 (1.3B, document_parse capability)
- Synchronous image endpoint: POST /v1/document-parse
- Asynchronous PDF/job endpoints: POST /v1/document-parse/jobs, GET /v1/document-parse/jobs/{id}
- Billing unit: platform credits (NOT USD). Default promotional rate is 0.03 credits / 1M input
  and 0.03 credits / 1M output tokens. Do not assume credits equal USD or renew monthly.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import httpx

from ai_engine.providers.retry_policy import http_status_to_error
from ai_engine.tools.paddle_ocr import OcrTextResult
from app.core.exceptions import ProviderPermanentError, ProviderSchemaError, ProviderTransientError

DEFAULT_MODELBEST_BASE_URL = "https://api.modelbest.ai/v1"
DEFAULT_MINICPM_OCR_MODEL = "MiniCPM-OCR-1.0"
DEFAULT_INPUT_CREDITS_PER_1M = 0.03
DEFAULT_OUTPUT_CREDITS_PER_1M = 0.03


def calculate_modelbest_credits(
    input_tokens: int,
    output_tokens: int,
    *,
    input_rate_per_1m: float = DEFAULT_INPUT_CREDITS_PER_1M,
    output_rate_per_1m: float = DEFAULT_OUTPUT_CREDITS_PER_1M,
) -> float:
    """Compute ModelBest platform credit consumption (kept strictly separate from USD)."""
    in_tok = max(0, int(input_tokens or 0))
    out_tok = max(0, int(output_tokens or 0))
    return (in_tok * float(input_rate_per_1m) + out_tok * float(output_rate_per_1m)) / 1_000_000


def _extract_usage(body: dict[str, Any]) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) tolerantly from ModelBest response payloads."""
    usage = body.get("usage")
    if not isinstance(usage, dict):
        result = body.get("result")
        usage = result.get("usage") if isinstance(result, dict) and isinstance(result.get("usage"), dict) else {}
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    return max(0, input_tokens), max(0, output_tokens)


def _extract_text_and_confidence(body: dict[str, Any]) -> tuple[str, float | None, list[dict[str, Any]]]:
    """Tolerantly extract markdown/text, optional confidence, and per-page metadata."""
    root = body.get("result") if isinstance(body.get("result"), dict) else body
    pages_out: list[dict[str, Any]] = []
    texts: list[str] = []
    confidences: list[float] = []

    for key in ("markdown", "md_results", "content", "text"):
        val = root.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val.strip())
            break

    # ModelBest /v1/document-parse returns OpenAI-style choices[0].message.content.
    if not texts and isinstance(root.get("choices"), list) and root["choices"]:
        first_choice = root["choices"][0]
        if isinstance(first_choice, dict):
            msg = first_choice.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
                texts.append(msg["content"].strip())
            elif isinstance(first_choice.get("text"), str) and first_choice["text"].strip():
                texts.append(first_choice["text"].strip())

    raw_pages = root.get("pages")
    if isinstance(raw_pages, list):
        for idx, page in enumerate(raw_pages, start=1):
            if not isinstance(page, dict):
                continue
            page_text = ""
            for key in ("markdown", "md_results", "content", "text"):
                val = page.get(key)
                if isinstance(val, str) and val.strip():
                    page_text = val.strip()
                    break
            if not page_text and isinstance(page.get("blocks"), list):
                block_parts = []
                for blk in page["blocks"]:
                    if isinstance(blk, dict):
                        c = blk.get("content") or blk.get("text") or blk.get("markdown")
                        if isinstance(c, str) and c.strip():
                            block_parts.append(c.strip())
                page_text = "\n".join(block_parts).strip()
            conf = page.get("confidence")
            if isinstance(conf, (int, float)):
                confidences.append(float(conf))
            pages_out.append(
                {
                    "page_no": int(page.get("page_no") or page.get("page") or idx),
                    "text": page_text,
                    "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                }
            )
            if not texts and page_text:
                texts.append(page_text)

    if not texts:
        blocks = root.get("blocks") or root.get("layout_details") or []
        if isinstance(blocks, list):
            for blk in blocks:
                if isinstance(blk, dict):
                    c = blk.get("markdown") or blk.get("content") or blk.get("text")
                    if isinstance(c, str) and c.strip():
                        texts.append(c.strip())
                    conf = blk.get("confidence")
                    if isinstance(conf, (int, float)):
                        confidences.append(float(conf))

    raw_conf = root.get("confidence")
    if isinstance(raw_conf, (int, float)):
        confidence: float | None = float(raw_conf)
    elif confidences:
        confidence = sum(confidences) / len(confidences)
    else:
        confidence = None

    joined = "\n\n".join(t for t in texts if t.strip()).strip()
    return joined, confidence, pages_out


def _file_ext(mime_type: str, filename: str) -> str:
    if "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext in {"pdf", "png", "jpg", "jpeg", "gif", "bmp", "webp"}:
            return ext
    mt = mime_type.lower()
    if "pdf" in mt:
        return "pdf"
    if "jpeg" in mt or "jpg" in mt:
        return "jpg"
    if "webp" in mt:
        return "webp"
    if "gif" in mt:
        return "gif"
    if "bmp" in mt:
        return "bmp"
    return "png"


class MiniCPMOCRAdapter:
    """Async adapter for ModelBest's MiniCPM-OCR-1.0 Document Parse API."""

    provider = "modelbest"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_MODELBEST_BASE_URL,
        model: str = DEFAULT_MINICPM_OCR_MODEL,
        timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 2.0,
        input_credits_per_1m: float = DEFAULT_INPUT_CREDITS_PER_1M,
        output_credits_per_1m: float = DEFAULT_OUTPUT_CREDITS_PER_1M,
        upright: bool = True,
        recognize_seal: bool = True,
        sleep=asyncio.sleep,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.input_credits_per_1m = float(input_credits_per_1m)
        self.output_credits_per_1m = float(output_credits_per_1m)
        self.upright = upright
        self.recognize_seal = recognize_seal
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        msg = ""
        try:
            body = resp.json()
            err = body.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("code") or "")[:300]
            else:
                msg = str(err or body.get("message") or body.get("detail") or "")[:300]
        except Exception:
            msg = resp.text[:300]
        raise http_status_to_error(self.provider, resp.status_code, msg)

    def _build_result(
        self,
        body: dict[str, Any],
        *,
        remote_job_id: str | None = None,
        state: str | None = None,
    ) -> OcrTextResult:
        text, confidence, pages = _extract_text_and_confidence(body)
        if not text:
            raise ProviderSchemaError("MiniCPM-OCR returned no text content", provider=self.provider)
        input_tokens, output_tokens = _extract_usage(body)
        credits_used = calculate_modelbest_credits(
            input_tokens,
            output_tokens,
            input_rate_per_1m=self.input_credits_per_1m,
            output_rate_per_1m=self.output_credits_per_1m,
        )
        ocr_meta = body.get("ocr") if isinstance(body.get("ocr"), dict) else {}
        raw_meta: dict[str, Any] = {
            "provider": self.provider,
            "model": body.get("model") or self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "credits_used": credits_used,
            "billing_unit": "credits",
            "estimated_cost_usd": None,  # ModelBest credits != USD
            "request_id": body.get("id") or body.get("request_id") or ocr_meta.get("request_id"),
            "remote_job_id": remote_job_id,
            "state": state,
        }
        if isinstance(ocr_meta.get("blocks"), list):
            raw_meta["block_count"] = len(ocr_meta["blocks"])
        if pages:
            raw_meta["pages"] = pages
        return OcrTextResult(text=text, confidence=confidence, raw_meta=raw_meta)

    async def upload_file(
        self,
        *,
        client: httpx.AsyncClient,
        file_bytes: bytes,
        mime_type: str,
        filename: str,
    ) -> str:
        """Upload binary to ModelBest POST /v1/files and return its file_id."""
        ext = _file_ext(mime_type, filename)
        upload_name = filename if "." in filename else f"{filename}.{ext}"
        files = {"file": (upload_name, file_bytes, mime_type)}
        url = f"{self.base_url}/files"
        try:
            resp = await client.post(
                url,
                headers=self._headers(),
                files=files,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTransientError("MiniCPM-OCR file upload timed out", provider=self.provider) from exc
        except httpx.HTTPError as exc:
            raise ProviderTransientError(
                f"MiniCPM-OCR file upload network error: {type(exc).__name__}", provider=self.provider
            ) from exc
        self._raise_for_status(resp)
        try:
            body = resp.json()
        except Exception as exc:
            raise ProviderSchemaError("MiniCPM-OCR file upload returned non-JSON response", provider=self.provider) from exc
        file_id = body.get("file_id") or body.get("id") or (body.get("data") or {}).get("id")
        if not file_id:
            raise ProviderSchemaError("MiniCPM-OCR file upload response missing file_id", provider=self.provider)
        return str(file_id)

    async def recognize_image_sync(
        self,
        *,
        client: httpx.AsyncClient,
        image_bytes: bytes,
        mime_type: str,
        filename: str,
    ) -> OcrTextResult:
        file_id = await self.upload_file(
            client=client,
            file_bytes=image_bytes,
            mime_type=mime_type,
            filename=filename,
        )
        payload = {
            "model": self.model,
            "file_id": file_id,
            "upright": self.upright,
            "recognize_seal": self.recognize_seal,
        }
        headers = {**self._headers(), "Content-Type": "application/json"}
        url = f"{self.base_url}/document-parse"
        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTransientError("MiniCPM-OCR request timed out", provider=self.provider) from exc
        except httpx.HTTPError as exc:
            raise ProviderTransientError(
                f"MiniCPM-OCR network error: {type(exc).__name__}", provider=self.provider
            ) from exc
        self._raise_for_status(resp)
        try:
            body = resp.json()
        except Exception as exc:
            raise ProviderSchemaError("MiniCPM-OCR returned non-JSON response", provider=self.provider) from exc
        if not isinstance(body, dict):
            raise ProviderSchemaError("MiniCPM-OCR returned unexpected JSON shape", provider=self.provider)
        return self._build_result(body)

    async def submit_job(
        self,
        *,
        client: httpx.AsyncClient,
        file_bytes: bytes,
        mime_type: str,
        filename: str,
    ) -> str:
        file_id = await self.upload_file(
            client=client,
            file_bytes=file_bytes,
            mime_type=mime_type,
            filename=filename,
        )
        payload = {
            "model": self.model,
            "file_id": file_id,
            "upright": self.upright,
            "recognize_seal": self.recognize_seal,
        }
        headers = {**self._headers(), "Content-Type": "application/json"}
        url = f"{self.base_url}/document-parse/jobs"
        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTransientError("MiniCPM-OCR job submit timed out", provider=self.provider) from exc
        except httpx.HTTPError as exc:
            raise ProviderTransientError(
                f"MiniCPM-OCR job submit network error: {type(exc).__name__}", provider=self.provider
            ) from exc
        self._raise_for_status(resp)
        try:
            body = resp.json()
        except Exception as exc:
            raise ProviderSchemaError("MiniCPM-OCR submit returned non-JSON response", provider=self.provider) from exc
        job_id = body.get("id") or body.get("job_id") or (body.get("data") or {}).get("id")
        if not job_id:
            raise ProviderSchemaError("MiniCPM-OCR submit response missing job id", provider=self.provider)
        return str(job_id)

    async def poll_job(self, *, client: httpx.AsyncClient, job_id: str) -> OcrTextResult:
        deadline = asyncio.get_event_loop().time() + self.timeout_seconds
        url = f"{self.base_url}/document-parse/jobs/{job_id}"
        while True:
            try:
                resp = await client.get(url, headers=self._headers(), timeout=30.0)
            except httpx.TimeoutException as exc:
                raise ProviderTransientError("MiniCPM-OCR poll timed out", provider=self.provider) from exc
            except httpx.HTTPError as exc:
                raise ProviderTransientError(
                    f"MiniCPM-OCR poll network error: {type(exc).__name__}", provider=self.provider
                ) from exc
            self._raise_for_status(resp)
            try:
                body = resp.json()
            except Exception as exc:
                raise ProviderSchemaError("MiniCPM-OCR poll returned non-JSON response", provider=self.provider) from exc
            if not isinstance(body, dict):
                raise ProviderSchemaError("MiniCPM-OCR poll returned unexpected JSON shape", provider=self.provider)
            state = str(body.get("status") or body.get("state") or "").lower()
            if state in {"completed", "succeeded", "success", "done", "finished"}:
                return self._build_result(body, remote_job_id=job_id, state=state)
            if state in {"failed", "fail", "error", "cancelled", "canceled", "expired"}:
                err = body.get("error")
                if isinstance(err, dict):
                    msg = str(err.get("message") or err.get("code") or "MiniCPM-OCR job failed")[:300]
                else:
                    msg = str(err or body.get("message") or "MiniCPM-OCR job failed")[:300]
                raise ProviderPermanentError(msg, provider=self.provider)
            if asyncio.get_event_loop().time() >= deadline:
                raise ProviderTransientError("MiniCPM-OCR job did not finish before timeout", provider=self.provider)
            await self._sleep(self.poll_interval_seconds)

    async def recognize_page(
        self,
        *,
        image_bytes: bytes,
        mime_type: str = "image/png",
        filename: str = "page",
        existing_job_id: str | None = None,
        on_job_created: Callable[[str], None] | None = None,
    ) -> OcrTextResult:
        """Recognize an image synchronously or a PDF asynchronously (resumable via job id)."""
        is_pdf = "pdf" in mime_type.lower() or filename.lower().endswith(".pdf")
        async with httpx.AsyncClient() as client:
            if existing_job_id:
                return await self.poll_job(client=client, job_id=existing_job_id)
            if is_pdf:
                job_id = await self.submit_job(
                    client=client,
                    file_bytes=image_bytes,
                    mime_type=mime_type,
                    filename=filename,
                )
                if on_job_created is not None:
                    on_job_created(job_id)
                return await self.poll_job(client=client, job_id=job_id)
            return await self.recognize_image_sync(
                client=client,
                image_bytes=image_bytes,
                mime_type=mime_type,
                filename=filename,
            )
