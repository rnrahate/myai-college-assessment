"""Application container: settings, clock, MongoDB, repositories, AI runtime and graphs.

Construction is synchronous and does not open network connections; `startup()` performs
the idempotent database initialization and connectivity checks. Tests and the offline
demo build containers with explicit Settings, a FixedClock, the in-memory checkpointer
and the inline dispatcher.
"""

from __future__ import annotations

import contextlib
from typing import Any

from ai_engine.jobs.dispatch import build_dispatcher
from ai_engine.memory.artifact_store import ArtifactStore, SimpleCache
from ai_engine.memory.checkpoint import build_checkpointer
from ai_engine.orchestration.graph_factory import build_graph_set
from ai_engine.orchestration.runner import GraphRunner
from ai_engine.providers.gateway import ProviderGateway
from ai_engine.providers.registry import Registry, get_registry
from ai_engine.streaming.publisher import ProgressPublisher
from ai_engine.tools.embeddings import build_embedding_backend
from ai_engine.tools.ocr_gateway import OcrGateway
from app.core.clock import Clock, SystemClock
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger
from app.repositories.academics import (
    ClassRepository,
    CounterRepository,
    EnrollmentRepository,
    SubjectRepository,
)
from app.repositories.audit import AuditRepository, UsageRepository
from app.repositories.documents import AttendanceRepository, DocumentRepository, GridFSStore
from app.repositories.evaluations import (
    EvaluationRepository,
    EvaluationRunRepository,
    ExtractedAnswerRepository,
    ResultRepository,
)
from app.repositories.exams import (
    ExamRepository,
    KnowledgeRepository,
    QuestionRepository,
    RubricRepository,
)
from app.repositories.identity import OrganizationRepository, SessionRepository, UserRepository
from app.repositories.jobs import (
    GrievanceRepository,
    JobRepository,
    NotificationRepository,
    ProgressRepository,
)
from app.repositories.submissions import SubmissionRepository
from infrastructure.mongodb.client import Mongo
from infrastructure.mongodb.indexes import init_database
from infrastructure.observability.tracing import Observability
from infrastructure.redis.bus import ProgressBus
from infrastructure.redis.sessions import UISessionStore

logger = get_logger(__name__)


class AppContainer:
    def __init__(
        self,
        settings: Settings,
        *,
        clock: Clock | None = None,
        checkpointer_backend: str = "mongo",
        dispatch: str | None = None,
        bus: ProgressBus | None = None,
        init_checkpointer: bool = True,
    ) -> None:
        self.settings = settings
        self.clock: Clock = clock or SystemClock()
        self.mongo = Mongo.from_settings(settings)
        self.db = self.mongo.db

        # ---- repositories ----
        self.orgs = OrganizationRepository(self.db)
        self.users = UserRepository(self.db)
        self.sessions = SessionRepository(self.db)
        self.subjects = SubjectRepository(self.db)
        self.classes = ClassRepository(self.db)
        self.enrollments = EnrollmentRepository(self.db)
        self.counters = CounterRepository(self.db)
        self.exams = ExamRepository(self.db)
        self.questions = QuestionRepository(self.db)
        self.rubrics = RubricRepository(self.db)
        self.knowledge = KnowledgeRepository(self.db)
        self.documents = DocumentRepository(self.db)
        self.gridfs = GridFSStore(self.db, settings.mongodb_gridfs_bucket)
        self.attendance = AttendanceRepository(self.db)
        self.submissions = SubmissionRepository(self.db)
        self.extracted_answers = ExtractedAnswerRepository(self.db)
        self.extracted = self.extracted_answers
        self.evaluation_runs = EvaluationRunRepository(self.db)
        self.runs = self.evaluation_runs
        self.evaluations = EvaluationRepository(self.db)
        self.results = ResultRepository(self.db)
        self.jobs = JobRepository(self.db)
        self.progress = ProgressRepository(self.db, self.counters)
        self.notifications = NotificationRepository(self.db)
        self.grievances = GrievanceRepository(self.db)
        self.audit = AuditRepository(self.db)
        self.usage = UsageRepository(self.db)

        # ---- AI runtime ----
        self.registry: Registry = get_registry(settings.config_dir)
        self.gateway = ProviderGateway(
            settings=settings,
            registry=self.registry,
            usage_repo=self.usage,
            clock=self.clock.now,
        )
        self.artifacts = ArtifactStore(self.db)
        self.tavily_cache = SimpleCache(self.db)
        self.ocr = OcrGateway(settings, tracker=self.artifacts)
        self.embeddings = build_embedding_backend(settings)
        self.bus = bus
        # Browser console sessions (sid -> token bundle) live in Redis with a
        # sliding TTL tied to the refresh-token lifetime; see infrastructure/redis/sessions.py.
        self.ui_sessions = UISessionStore(
            settings.redis_url,
            ttl_seconds=settings.refresh_token_expire_days * 86400,
        )
        self.events = ProgressPublisher(self.progress, bus=bus, clock=self.clock)
        self.observability = Observability(settings)

        # ---- graphs / checkpointer ----
        self.checkpointer: Any | None = None
        self.sync_checkpoint_client: Any | None = None
        self.graphs: dict[str, Any] = {}
        if init_checkpointer:
            saver, sync_client = build_checkpointer(settings, self.mongo, backend=checkpointer_backend)
            self.checkpointer = saver
            self.sync_checkpoint_client = sync_client
            self.graphs = build_graph_set(checkpointer=saver)
        self.runner = GraphRunner(self)

        # ---- state flags ----
        self.db_initialized = False
        self.ready = False
        self.container_error: str | None = None

        # ---- dispatcher (resolved after all attributes exist) ----
        if dispatch:
            object.__setattr__(self.settings, "dispatch_mode", dispatch)
        self.dispatcher = build_dispatcher(self)

    # ------------------------------------------------------------------ lifecycle
    async def startup(self) -> None:
        """Idempotent DB initialization and connectivity checks. Never raises."""
        try:
            await self.mongo.ping()
            info = await init_database(self.db, self.settings.mongodb_gridfs_bucket)
            self.db_initialized = True
            self.ready = True
            logger.info(
                "database_ready",
                database=info.get("database"),
                collections_created=len(info.get("collections_created") or []),
                indexes_created=len(info.get("indexes_created") or []),
            )
        except Exception as exc:
            self.ready = False
            self.container_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.error("database_startup_failed", exc_type=type(exc).__name__, error=self.container_error)

    async def shutdown(self) -> None:
        with contextlib.suppress(Exception):
            await self.gateway.aclose()
        if self.sync_checkpoint_client is not None:
            with contextlib.suppress(Exception):
                self.sync_checkpoint_client.close()
        if self.bus is not None:
            with contextlib.suppress(Exception):
                await self.bus.close()
        with contextlib.suppress(Exception):
            await self.ui_sessions.close()
        with contextlib.suppress(Exception):
            self.observability.flush()
        with contextlib.suppress(Exception):
            await self.mongo.close()

    async def health(self) -> dict[str, Any]:
        db_ok = False
        redis_ok = False
        try:
            await self.mongo.client.admin.command("ping")
            db_ok = True
        except Exception:
            db_ok = False
        if self.bus is not None:
            try:
                redis_ok = await self.bus.ping()
            except Exception:
                redis_ok = False
        return {
            "database": db_ok,
            "database_name": self.settings.mongodb_database,
            "redis": redis_ok if self.bus is not None else None,
            "redis_configured": self.bus is not None,
            "ai_mode": self.settings.ai_mode,
            "dispatch_mode": self.dispatcher.name,
            "checkpointer": type(self.checkpointer).__name__ if self.checkpointer is not None else None,
            "observability": self.observability.status,
        }


def build_container(
    settings: Settings,
    *,
    clock: Clock | None = None,
    checkpointer_backend: str = "mongo",
    dispatch: str | None = None,
    with_bus: bool = True,
    bus: ProgressBus | None = None,
) -> AppContainer:
    if not settings.mongodb_configured:
        raise ServiceUnavailableError(
            "MONGODB_URI is not configured. Copy .env.example to .env and set MONGODB_URI.",
            code="DATABASE_NOT_CONFIGURED",
        )
    if bus is None and with_bus:
        bus = ProgressBus(settings.redis_url)
    return AppContainer(
        settings,
        clock=clock,
        checkpointer_backend=checkpointer_backend,
        dispatch=dispatch or settings.dispatch_mode,
        bus=bus,
    )
