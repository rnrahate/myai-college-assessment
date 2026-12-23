"""Identifier helpers."""

from __future__ import annotations

import secrets
import uuid


def new_id(prefix: str = "") -> str:
    value = uuid.uuid4().hex
    return f"{prefix}_{value}" if prefix else value


def new_token(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)


def stable_key(*parts: str) -> str:
    """Deterministic idempotency key from parts."""
    return ":".join(str(p) for p in parts)
