"""FastAPI application factory and production entrypoint (`uvicorn app.main:app`)."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.util.http import PARAMS_TO_REDACT

from app.api import health
from app.api.v1 import (
    academics,
    audit,
    auth,
    dashboards,
    exams,
    grievances,
    jobs,
    notifications,
    submissions,
)
from app.container import AppContainer, build_container
from app.core.config import Settings, get_settings
from app.core.error_handlers import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.middleware.rate_limit import RateLimitMiddleware
from app.middleware.request_context import RequestContextMiddleware

logger = get_logger(__name__)

API_PREFIX = "/api/v1"

# HTTP client spans record full URLs; Baidu-signed download links carry their credential here.
PARAMS_TO_REDACT.append("authorization")

DESCRIPTION = """
Backend API for the **MyAI College** agentic AI assessment system.

* **Authentication**: OAuth2-style bearer JWTs (`POST /api/v1/auth/login`). Access tokens are short-lived;
  refresh tokens rotate on every use and re-use revokes the whole session.
* **Authorization**: deterministic role + resource ownership + organization isolation checks. Students can only
  access assigned exams, their own submissions/results/grievances and the question paper while the exam is open.
  Answer keys and unapproved grading data are never exposed to students.
* **Lifecycle**: `DRAFT -> PREPARING -> READY -> OPEN -> CLOSED -> EVALUATING -> REVIEW_PENDING -> RESULTS_DECLARED -> GRIEVANCE_PERIOD -> ARCHIVED`.
  Results are published only by an explicit teacher declaration after review.
* **Progress**: authenticated server-sent events at `GET /api/v1/jobs/{job_id}/events` with replay via `Last-Event-ID`.
* **Errors**: every error uses the envelope `{"error": {"code", "message", "details", "request_id"}}`.
""".strip()


def _cors_origins(settings: Settings) -> list[str]:
    return [o.strip() for o in settings.cors_origins.split(",") if o.strip()]


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, app_env=cfg.app_env)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app_settings = app.state.settings
        configure_logging(app_settings.log_level, app_env=app_settings.app_env)
        c: AppContainer | None = getattr(app.state, "container", None)
        owns = False
        if c is None:
            try:
                c = build_container(app_settings)
                owns = True
            except Exception as exc:
                app.state.container_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                app.state.container = None
                logger.error("container_build_failed", error=app.state.container_error)
                c = None
            else:
                app.state.container = c
        if c is not None:
            app.state.container_error = None
            await c.startup()
            app.state.owns_container = owns
        logger.info(
            "api_started",
            environment=app_settings.app_env,
            ai_mode=app_settings.ai_mode,
            dispatch_mode=app_settings.dispatch_mode,
            database=app_settings.mongodb_database,
        )
        # Optional persistent browser session (Playwright). It starts lazily on
        # first use - never at boot - and the shutdown hook below flushes it if
        # anything opened it. Fail-soft: browser problems never block the API.
        browser_session = None
        try:
            from browser_session import get_browser_session

            browser_session = get_browser_session()
        except Exception as exc:
            logger.warning(
                "browser_session_unavailable",
                error=str(exc)[:200],
                exc_type=type(exc).__name__,
            )
            browser_session = None

        try:
            yield
        finally:
            if browser_session is not None:
                try:
                    await browser_session.close()
                except Exception as exc:
                    logger.warning(
                        "browser_session_shutdown_failed",
                        exc_type=type(exc).__name__,
                    )
            if c is not None and owns:
                await c.shutdown()
            logger.info("api_stopped")

    app = FastAPI(
        title="MyAI College Assessment API",
        version="1.0.0",
        description=DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        contact={"name": "MyAI College"},
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness probes."},
            {"name": "auth", "description": "Login, refresh rotation, logout and session management."},
            {"name": "users", "description": "Authenticated user profile."},
            {"name": "academics", "description": "Read-only class/subject directory for teachers."},
            {"name": "dashboards", "description": "Role-specific dashboard summaries."},
            {"name": "exams", "description": "Exam CRUD, document uploads, question papers, rubrics and results."},
            {"name": "submissions", "description": "Student submissions: upload, replace, preview and status."},
            {"name": "evaluations", "description": "Teacher review of evaluations and manual marks."},
            {"name": "grievances", "description": "Question-specific grievances and teacher decisions."},
            {"name": "notifications", "description": "Durable in-app notifications."},
            {"name": "jobs", "description": "Authorised durable job status, retry and SSE progress."},
            {"name": "audit", "description": "Immutable academic audit trail."},
        ],
    )
    app.state.settings = cfg
    app.state.container = container
    app.state.container_error = None
    app.state.owns_container = False

    # Middleware: added first = innermost. CORS must be outermost so error responses carry headers.
    app.add_middleware(RequestContextMiddleware, max_body_bytes=cfg.max_upload_bytes)
    app.add_middleware(
        RateLimitMiddleware,
        login_limit=cfg.login_rate_limit_per_minute,
        api_limit=cfg.api_rate_limit_per_minute,
    )
    origins = _cors_origins(cfg)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Last-Event-ID", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After", "Content-Disposition", "X-Document-SHA256"],
        )

    register_exception_handlers(app)

    # Health at root; business endpoints under /api/v1.
    app.include_router(health.router)
    for router in (
        auth.router,
        auth.users_router,
        academics.router,
        dashboards.router,
        exams.router,
        submissions.router,
        grievances.router,
        notifications.router,
        jobs.router,
        audit.router,
    ):
        app.include_router(router, prefix=API_PREFIX)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, Any]:
        return {
            "service": cfg.app_name,
            "version": "1.0.0",
            "docs": "/docs",
            "health": {"live": "/health/live", "ready": "/health/ready"},
            "api": API_PREFIX,
        }

    return app


app = create_app()

__all__ = ["app", "create_app"]
