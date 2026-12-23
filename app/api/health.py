"""Liveness and readiness probes (no authentication; no sensitive details)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from infrastructure.observability.metrics import METRICS

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", summary="Liveness probe")
async def live() -> dict[str, Any]:
    return {"status": "alive", "service": get_settings().app_name}


@router.get(
    "/metrics",
    summary="In-process metrics snapshot",
    description="Counters and timing histograms (jobs, graph runs). Never contains student data or credentials.",
)
async def metrics() -> dict[str, Any]:
    settings = get_settings()
    return {
        "service": settings.app_name,
        "environment": settings.app_env,
        "ai_mode": settings.ai_mode,
        "metrics": METRICS.snapshot(),
    }


@router.get(
    "/ready",
    summary="Readiness probe",
    description="Returns 200 only when the database is reachable and schema initialisation completed; 503 otherwise.",
)
async def ready(request: Request) -> JSONResponse:
    settings = get_settings()
    container = getattr(request.app.state, "container", None)
    if container is None:
        error = getattr(request.app.state, "container_error", None) or "Container not initialized"
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "service": settings.app_name, "reason": "dependencies_unavailable", "error": error},
        )
    checks = await container.health()
    is_ready = bool(container.ready and checks.get("database"))
    body: dict[str, Any] = {
        "status": "ready" if is_ready else "not_ready",
        "service": settings.app_name,
        "environment": settings.app_env,
        "checks": checks,
        "container_error": container.container_error,
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=body)
