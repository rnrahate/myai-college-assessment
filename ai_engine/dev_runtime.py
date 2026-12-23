"""Isolated development runtime for standalone graph execution (`langgraph dev` / Studio).

When graphs are executed outside the API/worker process (no GraphDeps context injected), nodes
fall back to this lazily constructed container. It uses the current environment settings, the
in-memory checkpointer (Studio owns its own persistence) and inline job dispatch so no Redis
worker is required. It is never used by production API/worker paths.
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import GraphDeps
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)

_dev_container: Any | None = None
_dev_deps: GraphDeps | None = None


def get_dev_container() -> Any:
    global _dev_container
    if _dev_container is not None:
        return _dev_container
    from app.container import AppContainer

    settings = Settings()
    if not settings.mongodb_configured:
        raise ServiceUnavailableError(
            "Development graph runtime needs MONGODB_URI. Copy .env.example to .env and configure MongoDB.",
            code="DATABASE_NOT_CONFIGURED",
        )
    # Isolated Studio database: standalone (`langgraph dev`) runs must never write into
    # the application database. See STUDIO_MONGODB_DATABASE in docs/ENVIRONMENT_CONFIGURATION.md.
    studio_settings = settings.model_copy(update={"mongodb_database": settings.studio_mongodb_database})
    container = AppContainer(
        studio_settings,
        checkpointer_backend="memory",
        dispatch="inline",
        bus=None,
        init_checkpointer=True,
    )
    _dev_container = container
    logger.info(
        "dev_graph_runtime_created",
        database=studio_settings.mongodb_database,
        ai_mode=studio_settings.ai_mode,
        dispatch_mode="inline",
    )
    return container


def get_dev_deps() -> GraphDeps:
    global _dev_deps
    if _dev_deps is None:
        container = get_dev_container()
        _dev_deps = GraphDeps(container=container, workflow_id="dev-runtime")
    return _dev_deps


def reset_dev_runtime() -> None:
    """Test helper: drop the cached dev container reference (does not close connections)."""
    global _dev_container, _dev_deps
    _dev_container = None
    _dev_deps = None
