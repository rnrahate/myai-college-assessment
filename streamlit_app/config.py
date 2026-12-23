"""Frontend configuration: API base URL, timeouts, design tokens.

Reads only public environment variables (never secrets): the client holds no
provider keys - every operation goes through the FastAPI backend.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------- API connection
API_BASE_URL = os.environ.get("MYAI_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

# Bounded timeouts (seconds). Uploads get a longer ceiling for slow links.
REQUEST_TIMEOUT = float(os.environ.get("MYAI_API_TIMEOUT", "20"))
UPLOAD_TIMEOUT = float(os.environ.get("MYAI_UPLOAD_TIMEOUT", "120"))
SSE_READ_TIMEOUT = float(os.environ.get("MYAI_SSE_TIMEOUT", "30"))

# Controlled retries for safe (idempotent) GETs only.
SAFE_GET_RETRIES = int(os.environ.get("MYAI_SAFE_GET_RETRIES", "2"))
SAFE_GET_BACKOFF = float(os.environ.get("MYAI_SAFE_GET_BACKOFF", "0.4"))

# ---------------------------------------------------------------- upload rules
# Mirrors ai_engine.guardrails.input_validator.ALLOWED_EXTENSIONS + settings.upload_max_mb.
ALLOWED_UPLOAD_EXTENSIONS = (".pdf", ".docx", ".jpg", ".jpeg", ".png")
MAX_UPLOAD_MB = int(os.environ.get("MYAI_MAX_UPLOAD_MB", "25"))

# ---------------------------------------------------------------- design tokens
# Swiss / International Typographic Grid palette (single source of truth for CSS + charts).
COLORS = {
    "bg": "#FFFFFF",
    "bg_warm": "#FFF9F0",
    "brand": "#F97316",
    "brand_hover": "#C2410C",
    "accent": "#FACC15",
    "highlight": "#FEF3C7",
    "text": "#18181B",
    "text_secondary": "#52525B",
    "border": "#E4E4E7",
    "success": "#15803D",
    "error": "#DC2626",
}

# Font stacks: Inter/Helvetica for text, IBM Plex Mono/JetBrains Mono for numerics.
FONT_SANS = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
FONT_MONO = "'IBM Plex Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace"

# 8px spacing system.
SPACE = {"xs": "4px", "sm": "8px", "md": "16px", "lg": "24px", "xl": "32px", "2xl": "48px"}

# ---------------------------------------------------------------- workflow stages
# Sanitized backend stage vocabulary (ai_engine/streaming/events.py) mapped to the
# two user-facing pipelines. Only these real stages drive the UI - never simulated progress.
DOCUMENT_STAGES: list[tuple[str, str]] = [
    ("job", "Document received"),
    ("file_validation", "Content inspection"),
    ("native_extraction", "Native text extraction"),
    ("ocr", "PaddleOCR-VL-1.8 scan"),
    ("ocr_fallback", "MiniCPM-OCR fallback"),
    ("extraction_completed", "Extraction validation"),
    ("question_formatting", "Structured formatting"),
    ("rubric", "Rubric preparation"),
    ("rubric_approval", "Awaiting teacher approval"),
]

EVALUATION_STAGES: list[tuple[str, str]] = [
    ("job", "Evaluation queued"),
    ("mapping", "Question-answer mapping"),
    ("embeddings", "Knowledge retrieval"),
    ("rubric", "Rubric-based evaluation"),
    ("evaluation", "AI evaluation"),
    ("verification", "Specialized verification"),
    ("feedback", "Marks and feedback"),
    ("review", "Teacher review"),
]

# Backend job/evaluation status -> UI badge semantic (event statuses are lowercase,
# durable job records are uppercase - tone_for() normalises before lookup).
STATUS_TONE: dict[str, str] = {
    "queued": "pending",
    "started": "running",
    "progress": "running",
    "running": "running",
    "retry": "retrying",
    "fallback": "retrying",
    "completed": "done",
    "completed_with_warnings": "done",
    "awaiting_approval": "waiting",
    "awaiting_review": "waiting",
    "needs_review": "waiting",
    "review": "waiting",
    "failed": "failed",
    "dead_letter": "failed",
    "paused": "waiting",
    "pending": "pending",
    "cancelled": "pending",
    "DRAFT": "pending",
    "PREPARING": "running",
    "READY": "pending",
    "OPEN": "running",
    "CLOSED": "pending",
    "EVALUATING": "running",
    "REVIEW_PENDING": "waiting",
    "RESULTS_DECLARED": "done",
    "GRIEVANCE_PERIOD": "waiting",
    "ARCHIVED": "pending",
    # Durable job records (app/repositories/jobs.py).
    "PENDING": "pending",
    "RUNNING": "running",
    "RETRY": "retrying",
    "COMPLETED": "done",
    # Evaluation runs / evaluations / submissions (result_service vocabulary).
    "NEEDS_REVIEW": "waiting",
    "AUTO_GRADED": "waiting",
    "REVIEWED": "done",
    "NOT_SUBMITTED": "pending",
    "SUBMITTED": "done",
    "ACTIVE": "done",
    "REPLACED": "pending",
}
