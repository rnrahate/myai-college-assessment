# AGENTS.md — Shared Project Context (MyAI College V1)

This file is the single entry point for every coding agent (OpenCode, Antigravity, or any
other) working on this repository. Read it first; keep it updated after every work session.

## Project

- **Name/version**: MyAI College V1 — agentic AI assessment system (backend-first).
- **Spec**: `MASTER_PROMPT for project.md` is the authoritative product/technical spec
  (sections 1–29). Where this repo deviates, the deviation is documented in
  `docs/IMPLEMENTATION_STATUS.md` and `docs/CHANGELOG.md`.
- **Stack (approved, do not change without owner approval)**: FastAPI + Pydantic, JWT/Argon2
  auth with teacher/student RBAC, MongoDB Atlas (GridFS + Atlas Vector Search), Taskiq +
  Redis Streams + Taskiq Scheduler, LangGraph (master graph + 7 subgraphs, MongoDB-backed
  checkpointer), Gemini Decision 2 + Groq fallback, Gemini Flash-Lite/Groq formatting,
  selective Gemini vision, BGE-small-en-v1.5 CPU embeddings, SymPy + conditional Tavily,
  SSE progress, LangSmith/Langfuse toggles (off by default), `uv` (Python 3.12 pinned),
  Ruff, Pytest. **Streamlit UI (Phase 10) complete**: `streamlit_app/` is an API-only
  client (centralized httpx; never touches MongoDB/Redis/providers/`.env`), Playwright
  browser-verified with screenshots in `docs/screenshots/`.

## Current OCR architecture (finalized 2026-12-22)

| Priority | Model | Provider | Billing |
|---|---|---|---|
| Primary | `PaddleOCR-VL-1.8` | Baidu AI Studio (hosted async jobs) | quota-based |
| Fallback | `MiniCPM-OCR-1.0` | ModelBest global API (`api.modelbest.ai/v1`) | platform **credits** (0.03/1M in, 0.03/1M out; credits ≠ USD) |
| ~~GLM-OCR~~ | **REMOVED** | — | Do not reintroduce (Z.AI key/endpoint/deps) |

- Fallback triggers only on: error, timeout, auth/quota/429, empty/corrupted output, or
  page quality below `OCR_CONFIDENCE_THRESHOLD`. Both providers are never called by default.
- If **both** providers fail: the page is checkpointed as `unresolved`, flagged for manual
  teacher review, and never fed into grading as if it were reliable.
- Rules for agents: never reintroduce GLM-OCR (`glm_ocr`, `zai`, `ZAI_API_KEY`,
  `GLM_OCR_*`) in code, config, env, tests, docs or diagrams. Historical records that
  mention GLM (e.g. the original MASTER_PROMPT, old checkpoints) stay untouched — never
  rewrite historical audit data.

## Ground rules for agents

1. **Source of truth is the current repo**, not conversation history. Inspect before editing.
2. Do not revert, duplicate or regenerate work done by other agents.
3. Offline by default: `AI_MODE=offline_fixture`; live/paid calls require
   `ALLOW_LIVE_AI_CALLS` / `ALLOW_PAID_AI_CALLS` **and** explicit owner authorization.
   No real student data (`ALLOW_REAL_STUDENT_DATA=false` until institutional sign-off).
4. No commits, no paid resources, no public deploys without explicit owner instruction.
5. Verification loop after any code change: `uv run ruff check .` and `uv run pytest`
   (both must pass — **175 tests**: 108 backend in `tests/{unit,integration,security,load}`
   + 67 frontend in `streamlit_app/tests`; streamlit-dependent tests skip via
   `importorskip` when the extra is absent; never load `.env` in tests:
   `tests/conftest.py` builds explicit `Settings`), plus
   `uv run python -c "from app.main import app"` for wiring changes. Install the frontend
   extras with `uv sync --extra streamlit --extra embeddings` (syncing only one extra
   uninstalls the other).
6. Keep this document set in sync after every session (see `docs/AGENT_HANDOFF.md`).

## Documentation map

| File | Purpose |
|---|---|
| `README.md` | Setup, OCR hierarchy, verification commands |
| `AGENTS.md` | This file — shared context and rules |
| `docs/ARCHITECTURE.md` | System architecture incl. OCR pipeline |
| `docs/FRONTEND.md` | Phase 10 Streamlit console: endpoint→screen map, run/env, design system, tests, limitations |
| `docs/screenshots/` | 11 browser-captured UI screenshots (teacher + student + login) |
| `docs/IMPLEMENTATION_STATUS.md` | Per-component status: done / partial / pending |
| `docs/CHANGELOG.md` | Session-by-session changes (incl. Antigravity OCR migration) |
| `docs/MODEL_REGISTRY.md` | Approved models/providers (registry mirror) |
| `docs/MODEL_APPROVALS.md` | Approval-gate record, live-verification checklist |
| `docs/ENVIRONMENT_CONFIGURATION.md` | Environment variables reference |
| `docs/AGENT_HANDOFF.md` | Next steps and open issues for the next agent |
| `docs/API_REFERENCE.md` | Endpoints, RBAC, error envelope |
| `docs/API_SETUP.md` / `docs/CONFIGURATION.md` / `docs/DATABASE_SETUP.md` | Run the API / env vars / collections+indexes+Atlas |
| `docs/TESTING.md` / `docs/DEPLOYMENT.md` / `docs/BENCHMARKS.md` | Test suite / Docker+CI / offline benchmark results |
| `docs/IMPLEMENTATION_PLAN.md` / `docs/PROGRESS.md` / `docs/DECISIONS.md` | Phases+acceptance / evidence-backed progress / decision log |

## Quick verification (run from repo root)

```powershell
uv run ruff check .            # lint
uv run pytest                  # unit tests (offline, mocked)
uv run python -c "from app.main import app; print(len(app.openapi()['paths']))"
uv run python scripts/benchmark_ocr_providers.py --dry-run
```
