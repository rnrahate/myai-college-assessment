# syntax=docker/dockerfile:1
# MyAI College V1 - API / worker / scheduler image (CPU only, uv, locked dependencies).
#
# Build:  docker build -t myai-college:local .
# Extras: "embeddings" is on by default; --build-arg UV_EXTRAS="embeddings streamlit" adds the UI,
#         --build-arg UV_EXTRAS="" gives a slim offline-fixture image.
# NOTE: written while the Docker daemon was not running locally - see docs/DEPLOYMENT.md.

FROM python:3.12-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_HTTP_TIMEOUT=600 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# uv is installed from its pinned image; the project pins Python 3.12 (<3.13).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# System certificates only: every network call in this service is an HTTPS API call.
RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app

# --- dependency layer (cached until pyproject.toml / uv.lock change) ---
COPY pyproject.toml uv.lock README.md ./
# UV_EXTRAS: space-separated optional extras ("embeddings", "streamlit", "embeddings streamlit").
ARG UV_EXTRAS="embeddings"
RUN uv sync --locked --no-dev --no-install-project $( [ -n "$UV_EXTRAS" ] && printf -- '--extra %s ' $UV_EXTRAS )

# --- application layer ---
COPY app ./app
COPY ai_engine ./ai_engine
COPY infrastructure ./infrastructure
COPY workers ./workers
COPY scheduler ./scheduler
COPY scripts ./scripts
COPY config ./config
COPY langgraph.json ./

# Same extras as above: `uv sync` removes any package whose extra is not requested.
RUN uv sync --locked --no-dev $( [ -n "$UV_EXTRAS" ] && printf -- '--extra %s ' $UV_EXTRAS ) && uv cache clean

# Runtime uses the virtualenv directly (no uv needed at start-up).
ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface

# Bake the embedding model in: the runtime user cannot write to /app, and start-up
# should not depend on a download.
RUN case " $UV_EXTRAS " in *" embeddings "*) \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')" ;; \
    esac

USER app
EXPOSE 8000

# Liveness only: readiness depends on MongoDB/Redis and is served at /health/ready.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=4)"

# Default start command is the API; docker-compose.yml overrides it for worker/scheduler:
#   API       uvicorn app.main:app --host 0.0.0.0 --port 8000
#   worker    taskiq worker workers.broker:broker
#   scheduler taskiq scheduler scheduler.scheduler:scheduler
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
