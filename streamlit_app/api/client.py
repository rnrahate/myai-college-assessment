"""Central httpx API client: the ONLY network path used by the Streamlit UI.

Design rules
------------
* No MongoDB, Redis, OCR, LLM or provider access from the frontend - every call
  goes through the FastAPI backend.
* Errors are normalised into :class:`ApiError` from the backend envelope
  ``{"error": {"code", "message", "details", "request_id"}}`` (HTTP status is kept).
* Access tokens are attached per request; on expiry the client performs ONE silent
  refresh (``POST /auth/refresh``) and replays the request once.
* Safe GETs retry a bounded number of times on transport errors / 429 / 5xx with
  a small backoff; POST/PATCH/DELETE are never retried automatically (they may
  have side effects) - callers surface the error instead.
* The client is transport-injectable (``httpx.MockTransport``) so tests run fully
  offline without a backend.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import httpx

from streamlit_app import config

# Error codes surfaced verbatim by the backend (app/core/errors.py vocabulary).
AUTH_ERROR_CODES = {"UNAUTHENTICATED", "TOKEN_EXPIRED", "INVALID_TOKEN"}


class ApiError(Exception):
    """Normalised backend error (or local transport failure)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "CLIENT_ERROR",
        status_code: int = 0,
        details: Any = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details
        self.request_id = request_id

    @property
    def is_auth(self) -> bool:
        return self.status_code in (401, 403) or self.code in AUTH_ERROR_CODES

    @property
    def is_retryable(self) -> bool:
        return self.status_code in (429, 500, 502, 503, 504) or self.code == "NETWORK_ERROR"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.message


def _parse_error(response: httpx.Response) -> ApiError:
    """Convert any non-2xx response into an ApiError using the backend envelope."""
    code = "HTTP_ERROR"
    message = f"Request failed ({response.status_code})."
    details: Any = None
    request_id: str | None = response.headers.get("x-request-id")
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or code)
            message = str(err.get("message") or message)
            details = err.get("details")
            request_id = str(err.get("request_id") or request_id or "") or None
        elif body.get("detail"):  # FastAPI validation errors
            code = "VALIDATION_ERROR"
            message = str(body["detail"])
            details = body
    if response.status_code == 401 and code not in AUTH_ERROR_CODES:
        code = "UNAUTHENTICATED"
    return ApiError(
        message, code=code, status_code=response.status_code, details=details, request_id=request_id
    )


class ApiClient:
    """Thin, typed wrapper over ``httpx.Client`` bound to one user session."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
        get_token: Callable[[], str | None] | None = None,
        get_refresh_token: Callable[[], str | None] | None = None,
        on_tokens: Callable[[dict[str, Any]], None] | None = None,
        on_unauthenticated: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = (base_url or config.API_BASE_URL).rstrip("/")
        self._get_token = get_token or (lambda: None)
        self._get_refresh_token = get_refresh_token or (lambda: None)
        self._on_tokens = on_tokens
        self._on_unauthenticated = on_unauthenticated
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout or config.REQUEST_TIMEOUT,
            transport=transport,
            headers={"User-Agent": "MyAI-College-Client/1.0"},
            follow_redirects=False,
        )

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------- plumbing
    def _headers(self) -> dict[str, str]:
        token = self._get_token()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _refresh(self) -> bool:
        """Silent refresh; returns True when a new access token is available."""
        refresh_token = self._get_refresh_token()
        if not refresh_token:
            return False
        try:
            response = self._client.post(
                "/api/v1/auth/refresh",
                json={"refresh_token": refresh_token},
                headers={"Authorization": ""},
            )
        except httpx.HTTPError:
            return False
        if response.status_code >= 400:
            return False
        payload = response.json()
        if self._on_tokens is not None:
            self._on_tokens(payload)
        return True

    def _notify_unauthenticated(self) -> None:
        if self._on_unauthenticated is not None:
            self._on_unauthenticated()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        content: bytes | None = None,
        files: Any = None,
        data: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        auth: bool = True,
        retry_safe: bool = False,
    ) -> Any:
        """Perform one HTTP request and return the decoded JSON body (or bytes).

        Raises :class:`ApiError` for every failure mode (transport, auth, backend).
        """
        method = method.upper()
        attempts = config.SAFE_GET_RETRIES + 1 if (retry_safe and method == "GET") else 1
        refreshed = False
        last_error: ApiError | None = None
        for attempt in range(attempts):
            try:
                response = self._client.request(
                    method,
                    path,
                    params=params,
                    json=json,
                    content=content,
                    files=files,
                    data=data,
                    headers=self._headers() if auth else {},
                    timeout=timeout or config.REQUEST_TIMEOUT,
                )
            except httpx.TimeoutException:
                last_error = ApiError("The server took too long to respond.", code="TIMEOUT")
            except httpx.HTTPError as exc:
                last_error = ApiError(
                    f"Network error: {exc.__class__.__name__}.", code="NETWORK_ERROR"
                )
            else:
                if response.status_code < 400:
                    if not response.content:
                        return None
                    content_type = response.headers.get("content-type", "")
                    if "application/json" in content_type:
                        return response.json()
                    return response.content
                error = _parse_error(response)
                # One silent refresh + replay for expired/missing access tokens.
                if auth and not refreshed and response.status_code == 401 and self._refresh():
                    refreshed = True
                    continue
                if error.is_auth:
                    self._notify_unauthenticated()
                last_error = error
                if not (retry_safe and method == "GET" and error.is_retryable):
                    raise error
            if attempt + 1 < attempts:
                self._sleep(config.SAFE_GET_BACKOFF * (attempt + 1))
        assert last_error is not None
        raise last_error

    # ------------------------------------------------------- convenience verbs
    def get(self, path: str, *, params: Mapping[str, Any] | None = None, **kw: Any) -> Any:
        return self.request("GET", path, params=params, retry_safe=True, **kw)

    def post(self, path: str, *, json: Any = None, **kw: Any) -> Any:
        return self.request("POST", path, json=json, **kw)

    def patch(self, path: str, *, json: Any = None, **kw: Any) -> Any:
        return self.request("PATCH", path, json=json, **kw)

    def delete(self, path: str, **kw: Any) -> Any:
        return self.request("DELETE", path, **kw)

    def upload(
        self,
        path: str,
        *,
        field: str,
        filename: str,
        payload: bytes,
        method: str = "POST",
        **kw: Any,
    ) -> Any:
        """Multipart upload (backend contract: field name is ``file``).

        ``method`` defaults to POST (first upload); answer-sheet replacement uses
        PUT to match ``PUT /api/v1/submissions/{id}``.
        """
        files = {field: (filename, payload)}
        return self.request(
            method,
            path,
            files=files,
            timeout=config.UPLOAD_TIMEOUT,
            **kw,
        )

    # --------------------------------------------------------------- auth flow
    def refresh_now(self) -> bool:
        """Attempt one silent refresh using the stored refresh token.

        Returns True when new tokens were delivered to ``on_tokens``.
        """
        return self._refresh()

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self.request(
            "POST",
            "/api/v1/auth/login",
            json={"email": email, "password": password},
            auth=False,
        )

    def refresh(self, refresh_token: str) -> dict[str, Any]:
        return self.request(
            "POST",
            "/api/v1/auth/refresh",
            json={"refresh_token": refresh_token},
            auth=False,
        )

    def logout(self, refresh_token: str | None = None, *, all_sessions: bool = False) -> Any:
        return self.request(
            "POST",
            "/api/v1/auth/logout",
            json={"refresh_token": refresh_token} if refresh_token else None,
            params={"all_sessions": str(all_sessions).lower()} if all_sessions else None,
        )

    # -------------------------------------------------------------- sse stream
    def stream_sse(
        self, path: str, *, last_event_id: str | None = None, timeout: float | None = None
    ) -> Iterator[dict[str, str]]:
        """Yield parsed Server-Sent Events from a backend job stream.

        Each yielded dict has ``event``, ``data`` (raw JSON string), ``id`` and
        ``retry`` keys when present. Raises :class:`ApiError` on HTTP failure.
        ``Last-Event-ID`` enables resuming a dropped stream server-side.
        """
        headers = self._headers()
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        try:
            with self._client.stream(
                "GET",
                path,
                headers=headers,
                timeout=timeout or config.SSE_READ_TIMEOUT,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _parse_error(response)
                yield from _iter_sse(response)
        except httpx.TimeoutException:
            # Idle timeout (no heartbeat): treat as a clean end; caller polls.
            return
        except httpx.HTTPError as exc:
            raise ApiError(
                f"Live updates interrupted: {exc.__class__.__name__}.",
                code="NETWORK_ERROR",
                status_code=0,
            ) from exc


def _iter_sse(response: httpx.Response) -> Iterator[dict[str, str]]:
    """Parse an SSE byte stream into event dicts (handles CRLF + multi-line data)."""
    event: dict[str, str] = {}
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line == "":
            if data_lines or event:
                event["data"] = "\n".join(data_lines)
                yield event
            event, data_lines = {}, []
            continue
        if line.startswith(":"):  # heartbeat comment
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "data":
            data_lines.append(value)
        else:
            event[field] = value
    if data_lines or event:
        event["data"] = "\n".join(data_lines)
        yield event
