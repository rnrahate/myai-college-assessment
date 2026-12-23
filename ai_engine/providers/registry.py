"""Central model/provider/policy registry loaded from config/*.yaml.

No secrets are stored here; only credential environment variable names.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    key: str
    provider: str
    task_family: str = ""
    tasks: list[str] = Field(default_factory=list)
    model_id: str
    api: str = ""
    modality: list[str] = Field(default_factory=list)
    credential_var: str | None = None
    sdk: str = ""
    free_tier: bool | str | None = None
    quota_notes: str = ""
    paid_pricing_usd_per_1m: dict[str, float] | None = None
    pricing_notes: str = ""
    limitations: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    endpoint: str | None = None
    verified_on: str = ""
    approval_status: str = "pending_owner_approval"
    fallback_key: str | None = None

    @property
    def approved(self) -> bool:
        return self.approval_status == "approved"

    @property
    def has_paid_pricing(self) -> bool:
        if not self.paid_pricing_usd_per_1m:
            return False
        return any(float(v) > 0 for v in self.paid_pricing_usd_per_1m.values())


class ProviderSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    kind: str
    base_url: str = ""
    sdk: str = ""
    credential_env: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 2
    notes: str = ""


class RoutePolicy(BaseModel):
    primary: str
    fallbacks: list[str] = Field(default_factory=list)
    min_confidence: float | None = None
    enabled: bool = True


class RegistryData(BaseModel):
    registry_version: str = ""
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    providers: dict[str, ProviderSpec] = Field(default_factory=dict)
    routing: dict[str, RoutePolicy] = Field(default_factory=dict)
    limits: dict[str, Any] = Field(default_factory=dict)
    rate_limits: dict[str, dict[str, Any]] = Field(default_factory=dict)
    budgets: dict[str, float] = Field(default_factory=dict)
    retry: dict[str, Any] = Field(default_factory=dict)
    scoring: dict[str, Any] = Field(default_factory=dict)
    version: str = ""


class Registry:
    def __init__(self, data: RegistryData) -> None:
        self.data = data

    @property
    def models(self) -> dict[str, ModelSpec]:
        return self.data.models

    @property
    def providers(self) -> dict[str, ProviderSpec]:
        return self.data.providers

    def model(self, key: str) -> ModelSpec:
        if key not in self.data.models:
            raise KeyError(f"Unknown model key in registry: {key}")
        return self.data.models[key]

    def route(self, task: str) -> RoutePolicy:
        if task not in self.data.routing:
            raise KeyError(f"No routing policy for task: {task}")
        return self.data.routing[task]

    def chain_for(self, task: str) -> list[ModelSpec]:
        policy = self.route(task)
        keys = [policy.primary, *policy.fallbacks]
        return [self.model(k) for k in keys if k in self.data.models]

    def limit(self, name: str, default: Any = None) -> Any:
        return self.data.limits.get(name, default)

    def rate_limit(self, model_id: str) -> dict[str, Any]:
        return self.data.rate_limits.get(model_id, {})

    def budget(self, name: str, default: float = 0.0) -> float:
        return float(self.data.budgets.get(name, default))

    def status(self) -> dict[str, Any]:
        return {
            "registry_version": self.data.registry_version,
            "models": {
                k: {"provider": m.provider, "model_id": m.model_id, "approval_status": m.approval_status}
                for k, m in self.data.models.items()
            },
            "routing_tasks": sorted(self.data.routing.keys()),
        }


def _resolve_config_dir(config_dir: str | Path) -> Path:
    p = Path(config_dir)
    if not p.is_absolute():
        candidate = PROJECT_ROOT / p
        if candidate.exists():
            return candidate
        return Path.cwd() / p
    return p


def load_registry(config_dir: str | Path = "config") -> Registry:
    d = _resolve_config_dir(config_dir)
    models_raw = yaml.safe_load((d / "models.yaml").read_text(encoding="utf-8")) or {}
    providers_raw = yaml.safe_load((d / "providers.yaml").read_text(encoding="utf-8")) or {}
    policies_raw = yaml.safe_load((d / "execution_policies.yaml").read_text(encoding="utf-8")) or {}

    models: dict[str, ModelSpec] = {}
    for m in models_raw.get("models", []):
        spec = ModelSpec.model_validate(m)
        models[spec.key] = spec

    providers: dict[str, ProviderSpec] = {}
    for name, p in (providers_raw.get("providers") or {}).items():
        providers[name] = ProviderSpec.model_validate({"name": name, **p})

    data = RegistryData(
        registry_version=models_raw.get("registry_version", ""),
        models=models,
        providers=providers,
        routing={k: RoutePolicy.model_validate(v) for k, v in (policies_raw.get("routing") or {}).items()},
        limits=policies_raw.get("limits") or {},
        rate_limits=policies_raw.get("rate_limits") or {},
        budgets=policies_raw.get("budgets") or {},
        retry=policies_raw.get("retry") or {},
        scoring=policies_raw.get("scoring") or {},
        version=str(policies_raw.get("version", "")),
    )
    return Registry(data)


@lru_cache(maxsize=4)
def _cached_registry(config_dir: str) -> Registry:
    return load_registry(config_dir)


def get_registry(config_dir: str = "config") -> Registry:
    return _cached_registry(config_dir)


def clear_registry_cache() -> None:
    _cached_registry.cache_clear()
