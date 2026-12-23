"""Shared fixtures: fully offline ApiClient built on ``httpx.MockTransport``.

No test may open a real socket, load ``.env`` or touch MongoDB/Redis - the
frontend is a pure HTTP client and is tested as one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from streamlit_app.api.client import ApiClient

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def handler_box() -> dict[str, Handler]:
    """Mutable holder so tests can swap behaviour between phases."""
    return {}


@pytest.fixture
def make_client(handler_box: dict[str, Handler]) -> Callable[..., ApiClient]:
    """Factory: ``make_client()`` -> ApiClient wired to the current handler."""

    def _make(**kwargs: Any) -> ApiClient:
        def dispatch(request: httpx.Request) -> httpx.Response:
            handler = handler_box.get("handler")
            if handler is None:
                return httpx.Response(500, json={"error": {"code": "NO_HANDLER", "message": "?"}})
            return handler(request)

        defaults: dict[str, Any] = {
            "base_url": "http://api.test",
            "transport": httpx.MockTransport(dispatch),
            "sleep": lambda _seconds: None,  # deterministic: no real backoff waits
        }
        defaults.update(kwargs)
        return ApiClient(**defaults)

    return _make


def json_response(status: int, payload: Any) -> httpx.Response:
    return httpx.Response(status, json=payload)


def error_response(status: int, code: str, message: str, **extra: Any) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": code, "message": message, **extra}}
    )
