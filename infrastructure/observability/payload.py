"""Shared trace-payload sanitisation for LangSmith/Langfuse.

Rules:
- Only JSON-safe scalars, depth-limited, strings truncated to 500 chars, list/dict
  sizes capped - so traces stay small and never mirror whole documents.
- Keys whose name looks like a credential (key/token/secret/password/authorization/
  credential) are redacted to `***` even if a caller accidentally passes them.
- Callers must still never pass raw student answers, reference answers or embeddings:
  emission points send identifiers, stage names, counts, timings and error types only.
"""

from __future__ import annotations

from typing import Any

_MAX_STR = 500
_MAX_ITEMS = 25
_SECRET_MARKERS = ("key", "token", "secret", "password", "authorization", "credential", "api_key", "private")


def _is_secret_name(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in _SECRET_MARKERS)


def sanitize(value: Any, *, key: str = "", depth: int = 0) -> Any:
    """Reduce arbitrary metadata to small JSON-safe scalars, redacting credentials."""
    if depth > 3:
        return "..."
    if key and _is_secret_name(key) and value not in (None, ""):
        return "***"
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= _MAX_STR else value[:_MAX_STR] + "..."
    if isinstance(value, (list, tuple)):
        return [sanitize(v, depth=depth + 1) for v in list(value)[:_MAX_ITEMS]]
    if isinstance(value, dict):
        return {str(k): sanitize(v, key=str(k), depth=depth + 1) for k, v in list(value.items())[:_MAX_ITEMS]}
    return type(value).__name__
