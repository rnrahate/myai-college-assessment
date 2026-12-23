"""Hosted PaddleOCR-VL adapter (primary OCR provider).

Contract implemented from the hosted AI Studio job API documentation
(https://ai.baidu.com/ai-doc/AISTUDIO/Mml7n69e7, verified 2026-12-22): submit a
file to the jobs endpoint, poll the job id, then download the JSONL result.
LIVE EXECUTION IS UNVERIFIED in this workspace (no PaddleOCR token configured);
the response parsing is intentionally tolerant and any contract mismatch surfaces
as a classified ProviderSchemaError/ProviderTransientError so the OCR gateway can
fall back to MiniCPM-OCR or flag the region for review.
"""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from typing import Any

import httpx

from ai_engine.providers.retry_policy import http_status_to_error
from app.core.exceptions import ProviderPermanentError, ProviderSchemaError, ProviderTransientError


@dataclass
class OcrTextResult:
    text: str
    confidence: float | None = None
    raw_meta: dict[str, Any] | None = None


def _extract_text_from_result_record(record: dict[str, Any]) -> str:
    """Tolerantly join OCR text/markdown fragments from one result JSONL record."""
    texts: list[str] = []
    result = record.get("result") if isinstance(record.get("result"), dict) else record
    layout = result.get("layoutParsingResults") or result.get("layout_parsing_results") or []
    if isinstance(layout, dict):
        layout = [layout]
    for item in layout:
        if not isinstance(item, dict):
            continue
        md = item.get("markdown")
        if isinstance(md, dict) and md.get("text"):
            texts.append(str(md["text"]))
            continue
        if isinstance(item.get("text"), str) and item["text"].strip():
            texts.append(item["text"])
            continue
        pruned = item.get("prunedResult") or item.get("pruned_result")
        if isinstance(pruned, dict):
            lines = pruned.get("rec_texts") or pruned.get("recTexts") or []
            if isinstance(lines, list):
                texts.extend(str(x) for x in lines if x)
    if not texts and isinstance(record.get("text"), str):
        texts.append(record["text"])
    return "\n".join(t.strip() for t in texts if str(t).strip()).strip()


class PaddleOCRAdapter:
    provider = "paddleocr_hosted"

    def __init__(
        self,
        *,
        token: str,
        base_url: str = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs",
        model: str = "PaddleOCR-VL-1.8",
        timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 2.0,
        sleep=asyncio.sleep,
    ) -> None:
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"bearer {self.token}"}

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            msg = ""
            try:
                body = resp.json()
                msg = str(body.get("errorMsg") or body.get("error") or body.get("message") or "")[:300]
            except Exception:
                msg = resp.text[:300]
            raise http_status_to_error(self.provider, resp.status_code, msg)

    async def submit_page(self, *, client: httpx.AsyncClient, image_bytes: bytes, mime_type: str, filename: str) -> str:
        ext = "png" if "png" in mime_type else "jpg"
        optional_payload = {
            "useDocOrientationClassify": True,
            "useDocUnwarping": False,
            "useChartRecognition": False,
        }
        data = {"model": self.model, "optionalPayload": json.dumps(optional_payload)}
        files = {"file": (f"{filename}.{ext}", image_bytes, mime_type)}
        try:
            resp = await client.post(self.base_url, headers=self._headers(), data=data, files=files, timeout=self.timeout_seconds)
        except httpx.TimeoutException as exc:
            raise ProviderTransientError("PaddleOCR submit timed out", provider=self.provider) from exc
        except httpx.HTTPError as exc:
            raise ProviderTransientError(f"PaddleOCR network error: {type(exc).__name__}", provider=self.provider) from exc
        self._raise_for_status(resp)
        try:
            body = resp.json()
        except Exception as exc:
            raise ProviderSchemaError("PaddleOCR submit returned non-JSON response", provider=self.provider) from exc
        job_id = (body.get("data") or {}).get("jobId") or body.get("jobId")
        if not job_id:
            raise ProviderSchemaError("PaddleOCR submit response did not include data.jobId", provider=self.provider)
        return str(job_id)

    async def poll_job(self, *, client: httpx.AsyncClient, job_id: str) -> OcrTextResult:
        deadline = asyncio.get_event_loop().time() + self.timeout_seconds
        url = f"{self.base_url}/{job_id}"
        while True:
            try:
                resp = await client.get(url, headers=self._headers(), timeout=30.0)
            except httpx.TimeoutException as exc:
                raise ProviderTransientError("PaddleOCR poll timed out", provider=self.provider) from exc
            except httpx.HTTPError as exc:
                raise ProviderTransientError(f"PaddleOCR poll network error: {type(exc).__name__}", provider=self.provider) from exc
            self._raise_for_status(resp)
            try:
                data = resp.json().get("data") or {}
            except Exception as exc:
                raise ProviderSchemaError("PaddleOCR poll returned non-JSON response", provider=self.provider) from exc
            state = str(data.get("state") or data.get("status") or "").lower()
            if state in {"done", "success", "succeeded", "completed", "finished"}:
                result_url_obj = data.get("resultUrl") or {}
                if isinstance(result_url_obj, dict):
                    jsonl_url = result_url_obj.get("resultUrl") or result_url_obj.get("jsonUrl") or result_url_obj.get("url")
                    if not jsonl_url:
                        for v in result_url_obj.values():
                            if isinstance(v, str) and v.startswith("http"):
                                jsonl_url = v
                                break
                else:
                    jsonl_url = str(result_url_obj)
                if not jsonl_url:
                    raise ProviderSchemaError("PaddleOCR completed job has no resultUrl", provider=self.provider)
                try:
                    res = await client.get(str(jsonl_url), timeout=60.0)
                    res.raise_for_status()
                    lines = [ln for ln in res.text.splitlines() if ln.strip()]
                    texts = []
                    for ln in lines:
                        try:
                            rec = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        t = _extract_text_from_result_record(rec)
                        if t:
                            texts.append(t)
                    text = "\n".join(texts).strip()
                except httpx.HTTPError as exc:
                    raise ProviderTransientError(f"PaddleOCR result download failed: {type(exc).__name__}", provider=self.provider) from exc
                if not text:
                    raise ProviderSchemaError("PaddleOCR returned an empty result", provider=self.provider)
                meta = data.get("extractProgress") if isinstance(data.get("extractProgress"), dict) else {}
                return OcrTextResult(text=text, confidence=None, raw_meta={"remote_job_id": job_id, "state": state, "progress": meta})
            if state in {"failed", "fail", "error", "cancelled", "canceled"}:
                msg = str(data.get("errorMsg") or data.get("error") or "PaddleOCR job failed")[:300]
                raise ProviderPermanentError(msg, provider=self.provider)
            if asyncio.get_event_loop().time() >= deadline:
                raise ProviderTransientError("PaddleOCR job did not finish before timeout", provider=self.provider)
            await self._sleep(self.poll_interval_seconds)

    async def recognize_page(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        filename: str,
        existing_job_id: str | None = None,
        on_job_created=None,
    ) -> OcrTextResult:
        async with httpx.AsyncClient() as client:
            job_id = existing_job_id
            if not job_id:
                job_id = await self.submit_page(client=client, image_bytes=image_bytes, mime_type=mime_type, filename=filename)
                if on_job_created is not None:
                    on_job_created(job_id)
            return await self.poll_job(client=client, job_id=job_id)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
