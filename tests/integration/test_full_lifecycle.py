"""End-to-end offline lifecycle: the executable demo, asserted as a regression test.

Runs the exact same code path as `uv run python -m scripts.run_agentic_demo`
(seed -> DRAFT -> OCR cascade -> teacher graph with rubric interrupt -> OPEN ->
submissions -> deadline -> evaluation with one injected fault and recovery ->
REVIEW_PENDING -> declare results -> grievance -> audit), but inside pytest against
the isolated test database, with assertions on the resulting state.
"""

from __future__ import annotations

from typing import Any

import pytest

DEAD_END_STATUSES = {"RESULTS_DECLARED", "GRIEVANCE_PERIOD", "ARCHIVED"}


@pytest.mark.slow
async def test_full_lifecycle_runs_on_the_real_graph_paths(
    container: Any, settings: Any
) -> None:
    from scripts.run_agentic_demo import demo

    rc = await demo([], container=container)
    assert rc == 0, "demo reported a failure (stdout is captured above)"

    # ---- exam lifecycle ----
    exams = await container.exams.find_many({}, limit=10)
    assert len(exams) == 1
    exam = exams[0]
    assert exam["status"] in DEAD_END_STATUSES, f"exam ended in {exam['status']}"

    # ---- results are published, differentiated and in range ----
    results = await container.results.find_many({"exam_id": exam["id"]}, limit=50)
    assert len(results) == 2
    totals = sorted(float(r["total_marks"]) for r in results)
    assert totals[0] > 0, "the weak submission must still score something"
    assert totals[-1] > totals[0], "the two submissions must be graded differently"
    assert totals[-1] <= float(exam["max_marks"])
    assert all(r.get("status") for r in results)

    # ---- the injected fault was hit, retried and recovered ----
    jobs = await container.jobs.list_by_exam(exam["id"])
    assert jobs, "the lifecycle must create durable jobs"
    assert all(j.get("status") == "COMPLETED" for j in jobs), [
        (j["id"], j.get("status"), j.get("last_error")) for j in jobs if j.get("status") != "COMPLETED"
    ]
    hit = [j for j in jobs if "INJECTED_INTERRUPTION" in str(j.get("last_error") or "")]
    assert hit, "the injected fault must have been observed"
    assert all(int(j.get("attempts") or 0) >= 2 for j in hit), "fault must force a retry"

    # ---- grievance raised and resolved ----
    grievances = await container.grievances.find_many({"exam_id": exam["id"]}, limit=10)
    assert len(grievances) == 1
    assert grievances[0]["status"] in {"RESOLVED", "REJECTED", "CLOSED"}

    # ---- audit trail is complete ----
    audits = await container.audit.find_many({"exam_id": exam["id"]}, limit=500)
    assert len(audits) >= 10, f"only {len(audits)} audit events recorded"
    actions = {a.get("action") for a in audits}
    assert any("exam" in str(a) for a in actions)
    assert any("grievance" in str(a) for a in actions)

    # ---- no dead-lettered or stuck jobs anywhere in this database ----
    stuck = await container.jobs.list_by_status(["FAILED", "DEAD_LETTER"], limit=50)
    assert stuck == []
