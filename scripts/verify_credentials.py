"""Report credential presence/masking for every configured integration.

NEVER prints secret values - only `set (N chars)` / `empty` / `n/a`. Makes no network
calls and performs no authentication.

Usage:
    uv run python -m scripts.verify_credentials
"""

from __future__ import annotations

from ai_engine.providers.registry import get_registry
from scripts._common import banner, load_settings, run, setting_mask, table


async def main() -> int:
    settings = load_settings()
    registry = get_registry()

    banner("Runtime safety switches")
    table(
        ["switch", "value"],
        [
            ["APP_ENV", settings.app_env],
            ["AI_MODE", settings.ai_mode],
            ["ALLOW_LIVE_AI_CALLS", settings.allow_live_ai_calls],
            ["ALLOW_PAID_AI_CALLS", settings.allow_paid_ai_calls],
            ["ALLOW_REAL_STUDENT_DATA", settings.allow_real_student_data],
            ["ALLOW_OFFLINE_FIXTURES_IN_PRODUCTION", getattr(settings, "allow_offline_fixtures_in_production", False)],
            ["TRACE_IO_ENABLED", settings.trace_io_enabled],
        ],
    )

    banner("Core secrets")
    table(
        ["variable", "status"],
        [
            ["MONGODB_URI", "set" if settings.mongodb_configured else "empty"],
            ["JWT_SECRET_KEY", setting_mask(settings, "jwt_secret_key")],
            ["REDIS_URL", "set" if settings.redis_url else "empty"],
        ],
    )

    banner("Provider credentials (registry-driven)")
    rows: list[list[object]] = []
    missing_required = 0
    for name, provider in sorted(registry.providers.items()):
        env = provider.credential_env or ""
        attr = env.lower()
        status = setting_mask(settings, attr) if env else "n/a (no credential)"
        if env and status == "empty":
            missing_required += 1
        rows.append([name, provider.kind, env or "-", status, provider.base_url or "-"])
    table(["provider", "kind", "credential env", "status", "base url"], rows)

    banner("Observability credentials")
    table(
        ["variable", "status"],
        [
            ["LANGSMITH_API_KEY", setting_mask(settings, "langsmith_api_key")],
            ["LANGFUSE_PUBLIC_KEY", setting_mask(settings, "langfuse_public_key")],
            ["LANGFUSE_SECRET_KEY", setting_mask(settings, "langfuse_secret_key")],
            ["LANGSMITH_TRACING", settings.langsmith_tracing],
            ["LANGFUSE_ENABLED", settings.langfuse_enabled],
        ],
    )

    banner("Result")
    print(f"providers missing credentials: {missing_required}")
    print("No secret values were displayed. No network calls were made.")
    if not settings.mongodb_configured:
        print("[warn] MONGODB_URI is empty - database-backed commands will fail.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
