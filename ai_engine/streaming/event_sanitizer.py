"""Sanitises progress events before persistence/streaming.

Removes private reasoning, prompts, answer/key text, raw student responses,
embeddings, credentials and oversized metadata. Only safe status information
survives; allowed meta keys are restricted to short scalar/list values.
"""

from __future__ import annotations

import re
from typing import Any

_FORBIDDEN_KEY_PARTS = (
    "token",
    "secret",
    "password",
    "api_key",
    "apikey",
    "prompt",
    "reasoning",
    "answer_text",
    "student_answer",
    "reference_answer",
    "raw_text",
    "embedding",
    "authorization",
    "cookie",
    "jwt",
)
_ALLOWED_META_KEYS = {
    "q_no",
    "question_no",
    "page_no",
    "pages_total",
    "pages_resolved",
    "provider",
    "model",
    "fallback",
    "mode",
    "attempt",
    "attempts",
    "max_attempts",
    "confidence",
    "flag",
    "flags",
    "rubric_version",
    "knowledge_version",
    "questions_version",
    "rubric_id",
    "run_id",
    "evaluation_id",
    "grievance_id",
    "student_ref",
    "submission_id",
    "job_type",
    "result_status",
    "score_count",
    "error_code",
    "rule",
}
_SECRET_PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+"), r"\1[redacted]"),
    (re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)\S+"), r"\1[redacted]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[redacted]"),
    (re.compile(r"\bgsk_[0-9A-Za-z]{20,}\b"), "[redacted]"),
    (re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"), "[redacted]"),
]


def scrub_text(text: str, *, max_len: int = 300) -> str:
    t = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        t = pat.sub(repl, t)
    t = re.sub(r"[\x00-\x1f\x7f]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:max_len]


def sanitize_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        key = str(k)
        low = key.lower()
        if any(part in low for part in _FORBIDDEN_KEY_PARTS):
            continue
        if key not in _ALLOWED_META_KEYS:
            continue
        if isinstance(v, (int, float, bool)) or v is None:
            out[key] = v
        elif isinstance(v, str):
            out[key] = scrub_text(v, max_len=120)
        elif isinstance(v, (list, tuple)):
            out[key] = [scrub_text(str(x), max_len=60) for x in list(v)[:10]]
    return out


def sanitize_event(event: dict[str, Any]) -> dict[str, Any]:
    safe = {
        "event_id": event.get("event_id"),
        "job_id": event.get("job_id"),
        "workflow_id": event.get("workflow_id"),
        "exam_id": event.get("exam_id"),
        "org_id": event.get("org_id"),
        "stage": event.get("stage"),
        "status": event.get("status"),
        "message": scrub_text(event.get("message") or "", max_len=300),
        "timestamp": event.get("timestamp"),
        "completed": event.get("completed"),
        "total": event.get("total"),
        "retryable": event.get("retryable"),
        "terminal": bool(event.get("terminal", False)),
        "meta": sanitize_meta(event.get("meta")),
    }
    if "seq" in event:
        safe["seq"] = event["seq"]
    return safe
