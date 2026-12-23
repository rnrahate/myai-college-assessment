"""List every model in the central registry (config/models.yaml) with approval status.

Read-only, offline: no credentials and no network access required.

Usage:
    uv run python -m scripts.list_available_models
"""

from __future__ import annotations

from ai_engine.providers.registry import get_registry
from scripts._common import banner, load_settings, run, table


async def main() -> int:
    settings = load_settings()
    registry = get_registry()

    banner(f"Model registry (version {registry.data.registry_version or 'n/a'})")
    rows: list[list[object]] = []
    for key, m in registry.models.items():
        rows.append(
            [
                key,
                m.provider,
                m.model_id,
                m.task_family,
                ", ".join(m.tasks),
                m.approval_status,
                m.fallback_key or "-",
                m.credential_var or "-",
            ]
        )
    table(["key", "provider", "model id", "family", "tasks", "approval", "fallback", "credential"], rows)

    banner("Routing policies (execution_policies.yaml)")
    route_rows: list[list[object]] = []
    for task, policy in sorted(registry.data.routing.items()):
        route_rows.append(
            [task, policy.primary, ", ".join(policy.fallbacks) or "-", policy.min_confidence or "-", policy.enabled]
        )
    table(["task", "primary", "fallbacks", "min confidence", "enabled"], route_rows)

    banner("Budgets (paid calls only; USD)")
    budget_rows = [[k, v] for k, v in sorted(registry.data.budgets.items())]
    if budget_rows:
        table(["budget", "value"], budget_rows)
    else:
        print("none configured")

    banner("Summary")
    approved = sum(1 for m in registry.models.values() if m.approval_status == "approved")
    print(f"models: {len(registry.models)}  approved: {approved}  routing tasks: {len(registry.data.routing)}")
    print(f"ai_mode={settings.ai_mode} live_calls_allowed={settings.live_calls_allowed}")
    print("(Listing models is not a live provider call; see scripts.verify_providers for gates.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
