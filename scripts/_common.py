"""Shared helpers for the operational scripts: settings, output, masking, async runner."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable, Coroutine
from typing import Any

from app.core.config import Settings

# MongoDB used ONLY by the scripts' explicit `--local` opt-in flag. Every default
# path targets the configured MONGODB_URI (Atlas, read from .env) instead.
LOCAL_MONGO_URI = "mongodb://127.0.0.1:27017"


def load_settings(**overrides: Any) -> Settings:
    """Build Settings from `.env`/environment with explicit keyword overrides.

    Explicit kwargs take precedence over environment variables (pydantic-settings
    priority: init > env > .env > defaults), so scripts can pin demo/test values.
    """
    return Settings(**overrides)


def run(main: Callable[[], Coroutine[Any, Any, int]] | Callable[[], int]) -> int:
    """Run an async or sync entrypoint, converting unhandled errors to exit code 1."""
    try:
        result = main()
        if asyncio.iscoroutine(result):
            return int(asyncio.run(result))
        return int(result)
    except KeyboardInterrupt:  # pragma: no cover
        print("Interrupted.")
        return 130
    except Exception as exc:  # pragma: no cover - top-level script guard
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def banner(title: str) -> None:
    print(f"\n=== {title} ===")


def mask(value: str | None) -> str:
    """Describe a secret without revealing it: `set (N chars)` or `empty`."""
    if not value:
        return "empty"
    return f"set ({len(value)} chars)"


def setting_mask(settings: Settings, attr: str) -> str:
    raw = getattr(settings, attr, None)
    if raw is None:
        return "n/a"
    text = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)
    return mask(text)


def table(headers: list[str], rows: list[list[Any]]) -> None:
    """Minimal aligned text table (no external dependency)."""
    str_rows = [[("" if cell is None else str(cell)) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in str_rows:
        print("  ".join(cell.ljust(widths[i]) if i < len(widths) else cell for i, cell in enumerate(row)))


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
