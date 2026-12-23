"""Central application configuration (Pydantic Settings, .env / environment driven)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Secrets use SecretStr so they never appear in logs/reprs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- Application ---
    app_name: str = "MyAI_College"
    app_env: Literal["development", "test", "demo", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # --- MongoDB ---
    mongodb_uri: str = ""
    mongodb_database: str = "myai_college"
    mongodb_checkpoint_database: str = "myai_agent_memory"
    mongodb_gridfs_bucket: str = "fs"
    vector_collection: str = "knowledge_chunks"
    vector_index_name: str = "knowledge_vector_index"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"

    # --- Auth ---
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # --- Gemini ---
    gemini_api_key: SecretStr = SecretStr("")
    gemini_decision_model: str = "gemini-decision-2"
    gemini_formatting_model: str = "gemini-3.5-flash-lite"
    gemini_vision_model: str = "gemini-3.8-flash"
    gemini_advanced_model: str = "gemini-4-hydrogen"

    # --- Groq ---
    groq_api_key: SecretStr = SecretStr("")
    groq_reasoning_model: str = "openai/gpt-oss-120b"
    groq_rubric_model: str = "openai/gpt-oss-120b"
    groq_evaluation_fallback_model: str = "openai/gpt-oss-120b"
    groq_formatting_model: str = "openai/gpt-oss-20b"
    groq_feedback_model: str = "openai/gpt-oss-20b"

    # --- OCR ---
    paddleocr_access_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("PADDLEOCR_ACCESS_TOKEN", "PADDLEOCR_API_KEY"),
    )
    paddleocr_model: str = "PaddleOCR-VL-1.8"
    paddleocr_api_url: str = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"

    modelbest_api_key: SecretStr = SecretStr("")
    modelbest_base_url: str = "https://api.modelbest.ai/v1"
    modelbest_ocr_model: str = "MiniCPM-OCR-1.0"
    modelbest_ocr_enabled: bool = True
    modelbest_input_credits_per_1m: float = 0.03
    modelbest_output_credits_per_1m: float = 0.03

    ocr_provider_order: str = "paddleocr,minicpm"
    ocr_max_provider_attempts: int = 2
    ocr_max_retries_per_provider: int = 2
    ocr_request_timeout_seconds: float = 120.0
    ocr_confidence_threshold: float = 0.85

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    embedding_dimension: int = 384

    # --- Verification ---
    tavily_api_key: SecretStr = SecretStr("")

    # --- Observability ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "myai-college-development"
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # When true, LangChain/LangGraph node inputs+outputs (incl. student answers) are sent
    # to LangSmith/Langfuse. Off by default: traces then carry identifiers, stage names,
    # timings and token counts only. Never enable with real student data without
    # institutional sign-off.
    trace_io_enabled: bool = False

    # --- Optional independent fallback ---
    optional_fallback_enabled: bool = False

    # --- Atlas Admin API (used ONLY by scripts/create_vector_index.py --apply) ---
    atlas_public_key: SecretStr = SecretStr("")
    atlas_private_key: SecretStr = SecretStr("")
    atlas_group_id: str = ""
    atlas_cluster_name: str = ""
    optional_fallback_provider: str = ""
    optional_fallback_api_key: SecretStr = SecretStr("")
    optional_fallback_model: str = ""

    # --- Safety switches ---
    allow_live_ai_calls: bool = False
    allow_paid_ai_calls: bool = False
    allow_real_student_data: bool = False

    # --- Operational settings (implementation-specific, safe defaults) ---
    ai_mode: Literal["offline_fixture", "live"] = "offline_fixture"
    allow_offline_fixtures_in_production: bool = False
    upload_max_mb: int = 25
    upload_max_pages: int = 60
    login_rate_limit_per_minute: int = 20
    api_rate_limit_per_minute: int = 300
    job_lease_seconds: int = 300
    job_max_attempts: int = 3
    job_retry_base_seconds: int = 30
    scheduler_interval_seconds: int = 30
    flow_ttl_seconds: int = 120
    dispatch_mode: Literal["taskiq", "inline"] = "taskiq"
    pdf_native_backend: Literal["pypdf", "pymupdf"] = "pypdf"
    allow_pymupdf: bool = False
    pymupdf_license_approved: bool = False
    studio_mongodb_database: str = "myai_college_studio_dev"
    config_dir: str = "config"
    atlas_vector_search_enabled: bool = False
    ocr_uncertainty_review_threshold: float = 0.55
    max_ocr_providers_per_region: int = 2
    max_vision_passes_per_page: int = 1
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    sse_poll_interval_seconds: float = 0.5
    sse_heartbeat_seconds: float = 15.0
    inline_jobs_synchronously: bool = False

    # Derived / limits
    max_upload_bytes: int = Field(default=0)

    @field_validator("log_level")
    @classmethod
    def _upper_log(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def _derive(self) -> Settings:
        if not self.max_upload_bytes:
            object.__setattr__(self, "max_upload_bytes", self.upload_max_mb * 1024 * 1024)
        return self

    # ----- convenience helpers -----
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def mongodb_configured(self) -> bool:
        return bool(self.mongodb_uri.strip())

    @property
    def live_calls_allowed(self) -> bool:
        return self.ai_mode == "live" and self.allow_live_ai_calls

    def require_jwt_secret(self) -> str:
        if not self.jwt_secret_key:
            raise RuntimeError(
                "JWT_SECRET_KEY is not configured. Copy .env.example to .env and set a long random value."
            )
        return self.jwt_secret_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
