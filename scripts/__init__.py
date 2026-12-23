"""MyAI College operational scripts package.

Every module is runnable as `uv run python -m scripts.<name>` and exposes `main() -> int`
for the `myai-college` console entry point (scripts/cli.py).

Ground rules (see AGENTS.md):
- Offline by default: no live/paid provider call ever happens without explicit flags
  AND `ALLOW_LIVE_AI_CALLS`/`ALLOW_PAID_AI_CALLS`.
- Never print secret values - only presence/masked status.
- Destructive/remote actions (`create_vector_index --apply`, live probes) are opt-in.
"""
