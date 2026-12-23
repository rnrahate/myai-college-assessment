"""Verify provider registry status, credential gates and (optionally) live reachability.

Default mode is offline and safe: it prints, for every model/provider, the approval
status, credential presence and whether the runtime gates (AI_MODE, ALLOW_LIVE_AI_CALLS,
ALLOW_PAID_AI_CALLS) would permit a call. No network traffic.

`--live` performs lightweight read-only model-listing probes (no inference, no billing
content) and is DOUBLE-GATED: it requires the flag AND `AI_MODE=live` +
`ALLOW_LIVE_AI_CALLS=true` (plus `ALLOW_PAID_AI_CALLS=true` for models with non-zero
listed pricing). Probes report HTTP status only - never credentials.

Usage:
    uv run python -m scripts.verify_providers
    uv run python -m scripts.verify_providers --live     # explicit authorization required
"""

from __future__ import annotations

import argparse
import sys

from ai_engine.providers.registry import get_registry
from scripts._common import banner, load_settings, run, table

# Read-only model-listing endpoints (no inference, no billed content).
_PROBES: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1/models",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
    "modelbest": "https://api.modelbest.ai/v1/models",
}


def _gates(settings, model) -> tuple[bool, str]:
    """Return (allowed, reason) for making any live call to this model."""
    if settings.ai_mode != "live":
        return False, "AI_MODE!=live"
    if not settings.allow_live_ai_calls:
        return False, "ALLOW_LIVE_AI_CALLS=false"
    if model.has_paid_pricing and not settings.allow_paid_ai_calls:
        return False, "ALLOW_PAID_AI_CALLS=false (paid pricing)"
    if model.approval_status != "approved":
        return False, f"approval={model.approval_status}"
    return True, "gates open"


async def _probe(provider_name: str, provider, settings) -> str:
    import httpx

    url = _PROBES[provider_name]
    attr = (provider.credential_env or "").lower()
    secret = getattr(settings, attr, None)
    key = secret.get_secret_value() if hasattr(secret, "get_secret_value") else (secret or "")
    if not key:
        return "skipped (no credential)"
    headers: dict[str, str] = {}
    if provider_name == "gemini":
        headers["x-goog-api-key"] = key  # keep the key out of the URL/logs
    else:
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
    except Exception as exc:
        return f"error ({type(exc).__name__})"
    return f"HTTP {resp.status_code}"


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify provider gates and optional live reachability.")
    parser.add_argument("--live", action="store_true", help="Run read-only model-list probes (double-gated).")
    args = parser.parse_args(argv)

    settings = load_settings()
    registry = get_registry()

    banner("Runtime gates")
    table(
        ["gate", "value"],
        [
            ["AI_MODE", settings.ai_mode],
            ["ALLOW_LIVE_AI_CALLS", settings.allow_live_ai_calls],
            ["ALLOW_PAID_AI_CALLS", settings.allow_paid_ai_calls],
            ["live_calls_allowed (combined)", settings.live_calls_allowed],
        ],
    )

    banner("Model gate matrix")
    rows: list[list[object]] = []
    blocked = 0
    for key, m in registry.models.items():
        allowed, reason = _gates(settings, m)
        if not allowed:
            blocked += 1
        rows.append([key, m.provider, m.model_id, m.approval_status, "yes" if allowed else "no", reason])
    table(["key", "provider", "model id", "approval", "callable?", "reason"], rows)

    banner("Offline fixtures")
    print(f"ai_mode={settings.ai_mode}: "
          + ("deterministic labelled fixtures are used for all AI tasks (offline mode)." if settings.ai_mode != "live"
             else "live mode - fixtures only for tasks with no credential, clearly labelled."))

    if not args.live:
        print("\nNo network calls were made. Run with --live for read-only reachability probes")
        print("(requires AI_MODE=live + ALLOW_LIVE_AI_CALLS=true; paid models also need ALLOW_PAID_AI_CALLS=true).")
        print(f"\n{blocked} model(s) currently blocked by gates (expected while offline/unpaid).")
        return 0

    # ---- explicit live probes (read-only model listings; no inference) ----
    if not settings.live_calls_allowed:
        print("\n[blocked] --live requested but live calls are not allowed:")
        print("          AI_MODE must be 'live' and ALLOW_LIVE_AI_CALLS=true.")
        return 1
    banner("Live reachability probes (read-only model listings)")
    probed = 0
    for name, provider in sorted(registry.providers.items()):
        if name not in _PROBES:
            print(f"{name:20s} no probe endpoint (documented; skipped)")
            continue
        status = await _probe(name, provider, settings)
        print(f"{name:20s} {status}")
        probed += 1
    print(f"\nprobed {probed} provider(s). Probes list available models only - no prompts, no grading.")
    return 0


if __name__ == "__main__":
    sys.exit(run(lambda: main()))
