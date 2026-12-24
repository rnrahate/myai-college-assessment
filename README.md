# MyAI College V1

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful%20Agents-1C3C3C?logo=langchain&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-2.x-E92063?logo=pydantic&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-8.0-47A248?logo=mongodb&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Taskiq%20Streams-FF4438?logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![uv](https://img.shields.io/badge/uv-lockfile%20managed-DE5FA3?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-lint%20%26%20format-F14E32?logo=ruff&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-175%20tests%20green-0A9EDC?logo=pytest&logoColor=white)
![Phase](https://img.shields.io/badge/Phase-10%20of%2010-brightgreen)
![License](https://img.shields.io/badge/licence-proprietary-lightgrey)

**Agentic AI assessment system** — teachers create exams and upload question papers,
students submit answers, and an agentic LLM pipeline (LangGraph master graph + 7
subgraphs) OCRs the documents, extracts answers, evaluates them against approved
rubrics, and produces declared results with full grievance handling. Backend-first
FastAPI service with teacher/student RBAC, durable async job execution (Taskiq +
Redis Streams), real-time SSE progress, and offline-first, fail-safe AI gating —
no live provider call ever happens without explicit authorization.

> **Status**: Phase 10 complete (Streamlit console) · **175 offline tests green** ·
> offline demo verified end-to-end (`DEMO OK`) · no production deployment claimed.
> The console is an API-only client (centralized httpx — no direct DB/graph access);
> see `docs/FRONTEND.md` for the endpoint→screen map.

---

## Requirements

| Requirement | Version / detail | Needed for |
|---|---|---|
| Python | **3.12** (pinned `>=3.12,<3.13`) | everything |
| [uv](https://docs.astral.sh/uv/) | latest (recommended installer) | `uv sync`, `uv run` |
| MongoDB | **8.0** (local or Atlas M0+) | data, GridFS, checkpoints |
| Redis | 7.x (server) | async jobs in `taskiq` mode (tests/demo run inline **without** Redis) |
| Docker + Compose | optional | containerized stack, LangGraph Studio |
| RAM / disk | ~1 GB deps base; `embeddings` extra adds torch (**~3 GB** on Linux) | optional BGE embeddings |
| OS | Windows / macOS / Linux | dev machine or server |

**No API keys are required to get started** — the default `AI_MODE=offline_fixture`
runs the entire system (tests, demo, API) on deterministic labelled fixtures.

---

## Install & run — three ways

### Option A — uv (recommended, local dev)

```powershell
# Windows (PowerShell) — on macOS/Linux use `python3.12` and a bash shell
uv sync --locked --extra streamlit --extra embeddings   # create .venv from uv.lock (184 pkgs)

Copy-Item .env.example .env       # macOS/Linux: cp .env.example .env
# edit .env → at minimum set JWT_SECRET_KEY (see key guide below)

uv run python -m scripts.init_database      # idempotent collections + indexes
uv run uvicorn app.main:app --reload --port 8000
# → http://127.0.0.1:8000/health/live · /health/ready · /docs  (49 OpenAPI paths)
```

Worker + scheduler (only for real async jobs — tests and the demo dispatch inline):

```powershell
uv run taskiq worker workers.broker:broker               # scalable
uv run taskiq scheduler scheduler.scheduler:scheduler    # SINGLETON — never run >1
```

Streamlit console (Phase 10; needs the API above — `MYAI_API_BASE_URL` defaults to
`http://127.0.0.1:8000`):

```powershell
uv run python -m scripts.seed_demo_data             # synthetic demo accounts (idempotent → Atlas)
$env:MYAI_API_BASE_URL = 'http://127.0.0.1:8000'
uv run streamlit run streamlit_app/app.py --server.port 8502   # 8501 may be occupied
# → http://localhost:8502 · login: teacher@demo.invalid / DemoPass!12345
```

### Option B — Docker Compose (closest to production)

```powershell
cp .env.example .env                 # Windows: Copy-Item .env.example .env
docker compose up --build            # Atlas (.env) + redis:7 + api + worker + scheduler
curl http://localhost:8000/health/live
docker compose logs -f api
docker compose down                  # stop; add -v to wipe volumes
```

- `MONGODB_URI` is read from `.env` → **Atlas** (the only datastore); only `REDIS_URL`
  is overridden to the in-network hostname automatically.
- Default build includes the `embeddings` extra. For a slim offline-only image:
  `$env:UV_EXTRAS=""; docker compose up --build`
  (`AI_MODE=live` **requires** the embeddings extra — startup fail-fasts otherwise).
- Worker/scheduler serve no HTTP; their healthchecks are disabled by design.

### Option C — pip + venv (no uv)

```powershell
python -m venv .venv
.venv\Scripts\activate               # macOS/Linux: source .venv/bin/activate
pip install -e ".[embeddings,streamlit]"
cp .env.example .env
python -m scripts.init_database
uvicorn app.main:app --port 8000
```

### First things to run (any option)

```powershell
uv run python -m scripts.run_agentic_demo   # full offline lifecycle → "DEMO OK" (myai_college_demo on Atlas)
uv run pytest                               # 175 tests (108 backend + 67 frontend; needs local MongoDB only)
```

---

## Configuration — every key in `.env.example` and where to get it

Copy `.env.example` → `.env` (gitignored — **never commit or print `.env`**).
Secrets are `SecretStr` in code, so they never appear in logs.

### Always required

| Variable | How to acquire |
|---|---|
| `JWT_SECRET_KEY` | Generate yourself: `python -c "import secrets; print(secrets.token_urlsafe(64))"` (or `openssl rand -hex 32`). Any long random string; keep it secret and stable — rotating it logs everyone out. |
| `MONGODB_URI` | **Atlas (default/required)**: [cloud.mongodb.com](https://cloud.mongodb.com) → Create free M0 cluster → Connect → Drivers → copy the `mongodb+srv://…` string (create a DB user + allow your IP first). **Local fallback**: `mongodb://127.0.0.1:27017` (only for offline work — tests/CI always use their own throwaway local Mongo). |
| `REDIS_URL` | **Local**: `docker run -d -p 6379:6379 redis:7-alpine` (or install Redis). **Cloud**: [Redis Cloud](https://redis.io/cloud) / Upstash free tier → connection URL. Not needed for tests/demo (inline dispatch). |

### AI providers — only for `AI_MODE=live` (gated)

| Variable | How to acquire | Cost note |
|---|---|---|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) → *Get API key* | Free tier available; `ALLOW_LIVE_AI_CALLS` + `ALLOW_PAID_AI_CALLS` gates enforced |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → *API Keys* | Free tier; fallback path only |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com) → sign up → API key | Conditional web verification only |

### OCR (2-tier: PaddleOCR primary, MiniCPM fallback)

| Variable | How to acquire | Cost note |
|---|---|---|
| `PADDLEOCR_ACCESS_TOKEN` | [Baidu AI Studio](https://aistudio.baidu.com) → account → access token (alias `PADDLEOCR_API_KEY` accepted) | Quota-based |
| `MODELBEST_API_KEY` | [ModelBest platform](https://www.modelbest.ai) → console → API key | **Credits** (0.03/1M in, 0.03/1M out — credits ≠ USD; confirm balance before live runs) |

Fallback triggers only on error/timeout/auth/quota/429/empty output/low quality.
**If both fail**: the page is checkpointed `unresolved`, flagged for manual teacher
review, and never fed into grading.

### Observability — optional, off by default

| Variable | How to acquire |
|---|---|
| `LANGSMITH_API_KEY` (+ `LANGSMITH_TRACING=true`) | [smith.langsmith.com](https://smith.langsmith.com) → Settings → API keys; set `LANGSMITH_PROJECT` |
| `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` (+ `LANGFUSE_ENABLED=true`) | [cloud.langfuse.com](https://cloud.langfuse.com) → Project → API keys; self-host `LANGFUSE_BASE_URL` if needed |

Leave `TRACE_IO_ENABLED=false` with real student data until institutional sign-off
(traces then carry identifiers/stages/timings only, never answers).

### Atlas Vector Search — optional

| Variable | How to acquire |
|---|---|
| `ATLAS_PUBLIC_KEY` / `ATLAS_PRIVATE_KEY` / `ATLAS_GROUP_ID` / `ATLAS_CLUSTER_NAME` | Atlas → Project Settings → *Access Managers* → API Keys (programmatic key + secret); Group ID = Project ID; Cluster name from your cluster. Used **only** by `scripts/create_vector_index.py --apply`; leave empty to print Atlas UI instructions instead. |
| `ATLAS_VECTOR_SEARCH_ENABLED` | Set `true` only after the index exists — queries are never silently faked. |

### Safety gates — leave as-is until authorized

| Variable | Default | Meaning |
|---|---|---|
| `ALLOW_LIVE_AI_CALLS` | `false` | Master switch for real provider calls |
| `ALLOW_PAID_AI_CALLS` | `false` | Allows quota-consuming endpoints |
| `ALLOW_REAL_STUDENT_DATA` | `false` | Must stay `false` until institutional sign-off |
| `AI_MODE` | `offline_fixture` | `offline_fixture` = deterministic fixtures; `live` = real adapters |
| `OPTIONAL_FALLBACK_*` | off | Independent extra fallback provider (optional) |

Everything else in `.env.example` (rate limits, upload limits, job leases, SSE
timing, model names, `CORS_ORIGINS`, …) has safe defaults — see
`docs/CONFIGURATION.md` for the full reference (local-only doc).

---

## Verification commands

```powershell
# Full verification loop (offline: no live provider calls, no real student data)
uv run ruff check .                       # lint
uv run pytest                             # 108 tests: unit / integration / security / load
uv run pytest -m "not slow"               # skip the end-to-end + throughput tests
uv run python -c "from app.main import app; print(len(app.openapi()['paths']))"

# Operational scripts (all documented commands)
uv run myai-college --help                # init-database, create-vector-index, verify-credentials,
                                          # list-models, verify-providers, seed-demo-data,
                                          # visualize-graph, run-demo, benchmark-ocr
uv run python -m scripts.run_agentic_demo # offline end-to-end lifecycle (myai_college_demo on Atlas)
uv run python scripts/benchmark_ocr_providers.py --dry-run

# Graph export / Studio (langgraph-cli 0.1.54 has no `dev`/`validate` command)
uv run python -m scripts.validate_graphs  # langgraph.json + all 7 graphs compile
uv run langgraph up                       # local Studio (requires Docker)
```

Tests live in `tests/{unit,integration,security,load}` with a shared `tests/conftest.py`
that builds explicit `Settings` (offline fixtures, unique local-Mongo database per test).
They never read your `.env`. See `docs/TESTING.md` (local-only doc).

---

## Repository layout

```text
app/                  FastAPI app: config, auth (JWT/RBAC), services, API routes, middleware
  api/v1/             exams, submissions, rubrics, evaluations, jobs (SSE), grievances,
                      notifications, academics, dashboards, auth, users
  core/               settings, logging, exceptions/error envelope, clock, IDs
  auth/               tokens, Argon2, sessions, role/permission matrix
ai_engine/            LangGraph master graph + 7 subgraphs, provider gateway, checkpointer,
                      tools (OCR, extraction, rubric rules, SymPy, Tavily, vision), RAG
infrastructure/       MongoDB async repos + indexes, GridFS, Redis/Taskiq, observability
workers/              Taskiq broker + durable execute_job (leases, retries, dead-letter)
scheduler/            singleton scheduler (reconciliation, deadlines, orphan cleanup)
scripts/              init_database, create_vector_index, verify_*, seed_demo_data,
                      visualize_graph, validate_graphs, run_agentic_demo,
                      benchmark_ocr_providers, cli
config/               models.yaml, providers.yaml, execution_policies.yaml
tests/                unit / integration / security / load + conftest.py (108 tests)
streamlit_app/        Phase 10 API-only client (planned)
.github/workflows/    CI: uv sync → ruff → pytest (mongo:8 service) → OpenAPI check
```

> `docs/` (architecture, API reference, decisions, changelog, …) and
> `MASTER_PROMPT for project.md` are **local-only** — intentionally gitignored and
> not part of the GitHub repository.

## OCR Provider Hierarchy

| Priority | Model | Provider | Billing Unit | API |
|---|---|---|---|---|
| Primary | `PaddleOCR-VL-1.8` | Baidu AI Studio | Quota-based | Async jobs (`paddleocr.aistudio-app.com/api/v2/ocr/jobs`) |
| Fallback | `MiniCPM-OCR-1.0` | ModelBest (Global) | Credits (`0.03` / 1M in, `0.03` / 1M out; **credits != USD**) | Upload `/v1/files` → JSON `/v1/document-parse` or `/v1/document-parse/jobs` (`api.modelbest.ai/v1`) |

> **Note:** GLM-OCR (Z.AI) was removed because it requires paid balance. MiniCPM credit rates are promotional/current platform figures and are **not** guaranteed permanent or equal to USD.

## OCR Fallback Workflow

```text
Uploaded Document
        |
Content Type & Quality Inspection
        |
Native Text Extraction Possible?
       / \
     Yes  No
      |    |
  pypdf /  PaddleOCR-VL-1.8
python-docx       |
      |    Quality Validation
      |         / \
      |      Pass  Fail
      |        |     |
      |        |  MiniCPM-OCR-1.0 (ModelBest)
      |        |     |
      +--------+-----+
                    |
          Final OCR Validation
                    |
        Structured Text Formatting
                    |
            Persistent Storage
```

Fallback triggers **only** on error, timeout, quota exhaustion / HTTP 429, empty/corrupted output, or low extraction quality (below `OCR_CONFIDENCE_THRESHOLD`). Successful pages are never re-scanned on checkpoint resume. If **both** providers fail, the page is checkpointed `unresolved` and flagged for manual teacher review — never graded.

## Key OCR Environment Variables

```dotenv
# PaddleOCR — Primary (also accepts PADDLEOCR_API_KEY)
PADDLEOCR_ACCESS_TOKEN=
PADDLEOCR_MODEL=PaddleOCR-VL-1.8
PADDLEOCR_API_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs

# MiniCPM — Fallback (ModelBest global API)
MODELBEST_API_KEY=
MODELBEST_BASE_URL=https://api.modelbest.ai/v1
MODELBEST_OCR_MODEL=MiniCPM-OCR-1.0
MODELBEST_OCR_ENABLED=true
MODELBEST_INPUT_CREDITS_PER_1M=0.03
MODELBEST_OUTPUT_CREDITS_PER_1M=0.03

# OCR execution policy
OCR_PROVIDER_ORDER=paddleocr,minicpm
OCR_MAX_PROVIDER_ATTEMPTS=2
OCR_MAX_RETRIES_PER_PROVIDER=2
OCR_REQUEST_TIMEOUT_SECONDS=120
OCR_CONFIDENCE_THRESHOLD=0.85
```

## Safety gates

Offline by default. Live/paid provider calls require `AI_MODE=live` **and**
`ALLOW_LIVE_AI_CALLS=true` (+ `ALLOW_PAID_AI_CALLS`), and real student data stays
disabled (`ALLOW_REAL_STUDENT_DATA=false`) until institutional sign-off.

## Limitations — unverified integrations (no production claim)

Verified locally: full offline test suite, end-to-end demo, Docker image build,
compose stack (`/health/live` + healthchecks), `scripts.validate_graphs`.
**Not yet verified** (documented, never silently mocked in production):

- Live OCR/LLM/Tavily provider calls (need credentials + explicit owner
  authorization; `verify_credentials`/`verify_providers` cover wiring only).
- MongoDB Atlas Vector Search queries (no Atlas cluster in this workspace).
- LangSmith/Langfuse trace visibility in their UIs (initialization live-verified).
- GitHub Actions CI first run (workflow written; needs a push).
- Any hosted production deployment — **none has been made or claimed**.
- Region-level OCR quality validation (page-level only) and OCR RPM enforcement
  are documented deviations.

Privacy/licence/cost: `.env` gitignored, secrets `SecretStr` + sanitized tracing,
`ALLOW_REAL_STUDENT_DATA=false`; PyMuPDF requires license approval
(`ALLOW_PYMUPDF=false`); provider spend is gated by `ALLOW_PAID_AI_CALLS` +
config-level rate/budget controls in the provider gateway.
