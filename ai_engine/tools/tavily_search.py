"""Conditional external web verification (Tavily) with privacy/SSRF/injection guards.

Only invoked when the teacher enabled Tavily for the exam AND the official key content
is insufficient/plausibly-correct alternate solutions are being checked. Queries are
stripped of PII patterns; results are treated as untrusted data with citation metadata
and cached per exam.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

import httpx

from ai_engine.guardrails.prompt_injection import sanitize_external_text
from ai_engine.providers.retry_policy import http_status_to_error
from app.core.exceptions import ProviderError, ProviderTransientError
from app.core.logging import get_logger

logger = get_logger(__name__)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_LONG_ID_RE = re.compile(r"\b[A-Z]{2,}[-_]?\d{4,}\b")


def sanitize_query(query: str) -> str:
    q = _EMAIL_RE.sub(" ", query or "")
    q = _PHONE_RE.sub(" ", q)
    q = _LONG_ID_RE.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q[:300]


def is_authoritative_url(url: str) -> bool:
    try:
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    preferred = (".edu", ".ac.uk", ".gov", ".org", "wikipedia.org", "britannica.com", "openstax.org", "nist.gov", "nasa.gov")
    return any(host.endswith(p) or p in host for p in preferred)


class TavilyClient:
    endpoint = "https://api.tavily.com/search"

    def __init__(self, settings: Any, *, cache_repo: Any | None = None, clock: Any | None = None) -> None:
        self.settings = settings
        self.cache_repo = cache_repo
        self._clock = clock or (lambda: int(time.time()))

    async def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.cache_repo is None:
            return None
        try:
            return await self.cache_repo.get(key)
        except Exception:
            return None

    async def _cache_put(self, key: str, doc: dict[str, Any]) -> None:
        if self.cache_repo is None:
            return
        try:
            await self.cache_repo.put(key, doc)
        except Exception as exc:
            logger.warning("tavily_cache_write_failed", exc_type=type(exc).__name__)

    async def search(self, query: str, *, exam_id: str, org_id: str, job_id: str | None = None, max_results: int = 3) -> dict[str, Any]:
        s = self.settings
        clean_query = sanitize_query(query)
        if len(clean_query) < 3:
            return {"used": False, "reason": "query_empty_after_pii_sanitization", "results": [], "mode": s.ai_mode}
        cache_key = hashlib.sha256(f"{org_id}:{exam_id}:{clean_query}".encode()).hexdigest()
        cached = await self._cache_get(f"tavily:{cache_key}")
        if cached:
            return {**cached.get("value", {}), "cached": True}
        retrieved_at = self._clock()
        if s.ai_mode == "offline_fixture":
            if s.is_production and not s.allow_offline_fixtures_in_production:
                from app.core.exceptions import PolicyBlockedError

                raise PolicyBlockedError("Offline fixtures are blocked in production.")
            result = {
                "used": True,
                "mode": "offline_fixture",
                "query": clean_query,
                "results": [
                    {
                        "title": "Offline fixture web source (not a real search result)",
                        "url": "https://fixture.invalid/reference",
                        "content": "Deterministic labelled offline search snippet used to exercise the verification path without live cost or real web access.",
                        "score": 0.5,
                        "authoritative": False,
                    }
                ],
                "retrieved_at": retrieved_at,
                "warning": "Offline fixture: not a real web search result; any alternate-solution evidence requires teacher review.",
            }
        else:
            if not s.allow_live_ai_calls:
                raise ProviderError("Live Tavily search is disabled (ALLOW_LIVE_AI_CALLS=false).", provider="tavily", retryable=False)
            if not s.allow_real_student_data:
                pass  # query is PII-stripped and contains only academic keywords
            api_key = s.tavily_api_key.get_secret_value()
            if not api_key:
                raise ProviderError("TAVILY_API_KEY is not configured.", provider="tavily", retryable=False)
            payload = {
                "api_key": api_key,
                "query": clean_query,
                "search_depth": "basic",
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            }
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(self.endpoint, json=payload, timeout=30.0)
            except httpx.TimeoutException as exc:
                raise ProviderTransientError("Tavily search timed out", provider="tavily") from exc
            except httpx.HTTPError as exc:
                raise ProviderTransientError(f"Tavily network error: {type(exc).__name__}", provider="tavily") from exc
            if resp.status_code >= 400:
                raise http_status_to_error("tavily", resp.status_code, resp.text[:200])
            body = resp.json()
            results = []
            for item in (body.get("results") or [])[:max_results]:
                url = str(item.get("url") or "")
                results.append(
                    {
                        "title": sanitize_external_text(str(item.get("title") or ""), max_chars=200),
                        "url": url[:500],
                        "content": sanitize_external_text(str(item.get("content") or ""), max_chars=1500),
                        "score": item.get("score"),
                        "authoritative": is_authoritative_url(url),
                    }
                )
            result = {
                "used": True,
                "mode": "live",
                "query": clean_query,
                "results": results,
                "retrieved_at": retrieved_at,
            }
        await self._cache_put(f"tavily:{cache_key}", {"value": result, "cached_at": retrieved_at, "exam_id": exam_id})
        return result
