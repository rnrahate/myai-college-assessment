"""Retry classification and backoff helpers."""

from __future__ import annotations

import random

from app.core.exceptions import (
    AppError,
    ProviderAuthError,
    ProviderError,
    ProviderPermanentError,
    ProviderSchemaError,
    ProviderTransientError,
    QuotaExceededError,
)

RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, ProviderError):
        if isinstance(exc, (ProviderSchemaError, ProviderAuthError)):
            return False
        if isinstance(exc, ProviderPermanentError):
            return False
        if isinstance(exc, QuotaExceededError):
            return False  # quota exhaustion is handled by fallback/review, not tight retry loops
        return bool(exc.retryable)
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, AppError):
        return bool(exc.retryable)
    return False


def http_status_to_error(provider: str, status: int, message: str = "") -> ProviderError:
    if status in (401, 403):
        return ProviderAuthError(message or f"Authentication/permission error ({status})", provider=provider, status=status)
    if status == 429:
        return QuotaExceededError(message or "Rate limited or quota exceeded", provider=provider, status=status, retryable=False)
    if status == 400:
        return ProviderPermanentError(message or "Malformed request", provider=provider, status=status)
    if status in RETRYABLE_HTTP or status >= 500:
        return ProviderTransientError(message or f"Transient provider error ({status})", provider=provider, status=status)
    return ProviderPermanentError(message or f"Provider error ({status})", provider=provider, status=status)


def backoff_seconds(attempt: int, *, base: float = 1.0, max_delay: float = 20.0, jitter_fraction: float = 0.25) -> float:
    raw = min(max_delay, base * (2 ** max(0, attempt - 1)))
    jitter = raw * jitter_fraction * random.random()
    return raw + jitter
