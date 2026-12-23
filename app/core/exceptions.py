"""Typed application exceptions with stable, safe error codes.

Distinguishes validation/auth/permission/conflict/policy failures (permanent)
from provider/infrastructure failures (transient, retryable). Details must never
contain secrets or raw student answers.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "INTERNAL_ERROR"
    retryable: bool = False

    def __init__(self, message: str, *, code: str | None = None, details: Any = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if details is not None:
            self.details = details
        if status_code is not None:
            self.status_code = status_code
        if not hasattr(self, "details"):
            self.details = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ValidationAppError(AppError):
    status_code = 422
    code = "VALIDATION_ERROR"


class AuthenticationError(AppError):
    status_code = 401
    code = "AUTHENTICATION_FAILED"


class TokenExpiredError(AuthenticationError):
    code = "TOKEN_EXPIRED"


class PermissionDeniedError(AppError):
    status_code = 403
    code = "PERMISSION_DENIED"


class PolicyBlockedError(AppError):
    status_code = 403
    code = "POLICY_BLOCKED"


class NotFoundError(AppError):
    status_code = 404
    code = "NOT_FOUND"


class ConflictError(AppError):
    status_code = 409
    code = "CONFLICT"


class InvalidStateTransitionError(ConflictError):
    code = "INVALID_STATE_TRANSITION"


class DeadlinePassedError(ConflictError):
    code = "DEADLINE_PASSED"


class DuplicateSubmissionError(ConflictError):
    code = "DUPLICATE_RESOURCE"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "PAYLOAD_TOO_LARGE"


class UnsupportedMediaError(AppError):
    status_code = 415
    code = "UNSUPPORTED_MEDIA_TYPE"


class QuarantinedFileError(AppError):
    status_code = 422
    code = "FILE_QUARANTINED"


class RateLimitError(AppError):
    status_code = 429
    code = "RATE_LIMITED"


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "SERVICE_UNAVAILABLE"
    retryable = True


class ProviderError(AppError):
    """Base class for AI provider errors (classified for retry/fallback)."""

    status_code = 502
    code = "PROVIDER_ERROR"

    def __init__(self, message: str, *, provider: str = "", status: int | None = None, retryable: bool | None = None, code: str | None = None) -> None:
        super().__init__(message, code=code)
        self.provider = provider
        self.provider_status = status
        if retryable is not None:
            self.retryable = retryable


class ProviderTransientError(ProviderError):
    code = "PROVIDER_TRANSIENT"
    retryable = True


class ProviderPermanentError(ProviderError):
    code = "PROVIDER_PERMANENT"
    retryable = False


class ProviderAuthError(ProviderPermanentError):
    code = "PROVIDER_AUTH_FAILED"


class QuotaExceededError(ProviderError):
    code = "QUOTA_EXCEEDED"
    retryable = True


class ProviderSchemaError(ProviderError):
    code = "PROVIDER_SCHEMA_ERROR"
    retryable = False


class ProviderTimeoutError(ProviderTransientError):
    code = "PROVIDER_TIMEOUT"


class CircuitOpenError(ProviderTransientError):
    code = "PROVIDER_CIRCUIT_OPEN"


class BudgetExceededError(AppError):
    status_code = 429
    code = "BUDGET_EXCEEDED"


class JobError(AppError):
    status_code = 500
    code = "JOB_FAILED"
