"""Structured logging configuration and correlation context.

Uses structlog with contextvars so request/workflow/job identifiers can be
attached without threading them through every call. A redaction processor strips
secret-looking keys and values before emission.
"""

from __future__ import annotations

import contextvars
import logging
import re
import sys
from typing import Any

import structlog

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
job_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)
workflow_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("workflow_id", default=None)
user_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("user_id", default=None)

_SENSITIVE_KEYS = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|authorization|refresh|private[_-]?key|access[_-]?token)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_\-]{20,}|gsk_[A-Za-z0-9]{10,}|Bearer\s+\S+)")
_REDACTED = "[REDACTED]"


def redact_value(key: str, value: Any) -> Any:
    if _SENSITIVE_KEYS.search(key):
        return _REDACTED
    if isinstance(value, str):
        if _SENSITIVE_VALUE.search(value):
            return _SENSITIVE_VALUE.sub(_REDACTED, value)
        if len(value) > 2000:
            return value[:2000] + "...[truncated]"
        return value
    if isinstance(value, dict):
        return {str(k): redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(key, v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def _redact_processor(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: redact_value(k, v) for k, v in event_dict.items()}


def _add_context(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    for name, var in (
        ("request_id", request_id_var),
        ("job_id", job_id_var),
        ("workflow_id", workflow_id_var),
        ("user_id", user_id_var),
    ):
        val = var.get()
        if val and name not in event_dict:
            event_dict[name] = val
    return event_dict


def configure_logging(level: str = "INFO", json_logs: bool | None = None, app_env: str = "development") -> None:
    """Idempotently configure stdlib logging + structlog."""
    lvl = getattr(logging, level.upper(), logging.INFO)
    if json_logs is None:
        json_logs = app_env in {"production", "staging"}
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=lvl, force=True)
    for noisy in ("pymongo", "httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(max(lvl, logging.WARNING))
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _add_context,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        _redact_processor,
    ]
    if json_logs:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=False))
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(lvl),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[return-value]


def bind_context(**kwargs: Any) -> None:
    ctx = {k: v for k, v in kwargs.items() if v is not None}
    if "request_id" in ctx:
        request_id_var.set(ctx["request_id"])
    if "job_id" in ctx:
        job_id_var.set(ctx["job_id"])
    if "workflow_id" in ctx:
        workflow_id_var.set(ctx["workflow_id"])
    if "user_id" in ctx:
        user_id_var.set(ctx["user_id"])
    if ctx:
        structlog.contextvars.bind_contextvars(**ctx)


def clear_context() -> None:
    request_id_var.set(None)
    job_id_var.set(None)
    workflow_id_var.set(None)
    user_id_var.set(None)
    structlog.contextvars.clear_contextvars()


def current_request_id() -> str | None:
    return request_id_var.get()


def current_job_id() -> str | None:
    return job_id_var.get()
