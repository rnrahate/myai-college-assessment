"""Request correlation, structured access logging and payload size guard middleware."""

from __future__ import annotations

import time
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.ids import new_id
from app.core.logging import clear_context, current_request_id, get_logger, request_id_var

logger = get_logger(__name__)

_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def build_error_body(code: str, message: str, request_id: str | None = None, details: Any = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": request_id or current_request_id(),
        }
    }


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, logs access summary, and rejects obviously oversized bodies."""

    def __init__(self, app: Any, *, max_body_bytes: int | None = None) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming = request.headers.get("x-request-id")
        request_id = incoming[:64] if incoming and incoming.replace("-", "").replace("_", "").isalnum() else new_id("req")
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status_code = 500
        try:
            if self.max_body_bytes is not None and request.method in {"POST", "PUT", "PATCH"}:
                content_length = request.headers.get("content-length")
                if (
                    content_length
                    and content_length.isdigit()
                    and int(content_length) > self.max_body_bytes + _MULTIPART_OVERHEAD_BYTES
                ):
                    response: Response = JSONResponse(
                        status_code=413,
                        content=build_error_body(
                            "PAYLOAD_TOO_LARGE",
                            "Request body exceeds the configured upload limit.",
                            details={"max_upload_bytes": self.max_body_bytes},
                        ),
                    )
                    response.headers["X-Request-ID"] = request_id
                    return response
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            path = request.url.path
            if not path.startswith("/health"):
                log = logger.info if status_code < 500 else logger.error
                log(
                    "http_request",
                    method=request.method,
                    path=path,
                    status_code=status_code,
                    duration_ms=duration_ms,
                    request_id=request_id,
                )
            request_id_var.reset(token)
            clear_context()
