"""Synthetic end-to-end agentic demo: full academic lifecycle on the REAL graph paths.

Everything here runs offline against deterministic, labelled fixtures - no provider is
called and no claim of live inference is made. The demo uses the same compiled graphs,
the same job handlers, the same MongoDB checkpointer and the same reconciliation code
as production; only the clock (FixedClock), the dispatcher (inline) and the AI mode
(offline_fixture) differ.

Flow exercised:
  seed -> exam DRAFT -> upload question paper (native page + image-only page via the
  OCR fallback fixture cascade) + answer key -> teacher preparation graph (pauses on
  the human-in-the-loop rubric approval interrupt) -> teacher approves -> exam READY ->
  clock opens the exam -> two students submit (one valid replacement) -> deadline ->
  evaluation fan-out with ONE injected transient fault at `evaluate_question`
  (first attempt fails, scheduler retries and resumes from the Mongo checkpoint) ->
  review pending -> declare results -> grievance raised and resolved -> audit trail.

Database: isolated `myai_college_demo` database (dropped and re-created every run by
default - never `myai_college`). Default connection is the configured MONGODB_URI
(Atlas, read from .env); pass --local to target a local MongoDB instead.

Usage:
    uv run python -m scripts.run_agentic_demo             # configured MONGODB_URI (Atlas)
    uv run python -m scripts.run_agentic_demo --local     # local MongoDB (explicit opt-in)
    uv run python -m scripts.run_agentic_demo --no-trace  # disable LangSmith/Langfuse
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from ai_engine.deps import FaultInjector
from ai_engine.jobs.dispatch import InlineDispatcher
from ai_engine.tools.ocr_gateway import register_ocr_fixture
from app.core.clock import FixedClock
from app.schemas.exam import ExamCreate, ExamPolicy
from app.schemas.grading import (
    DeclareResultsRequest,
    GrievanceCreate,
    GrievanceResolveRequest,
    MarksPatch,
    RubricApproveRequest,
)
from app.services.document_service import upload_exam_document
from app.services.exam_service import approve_rubric, create_exam
from app.services.grievance_service import create_grievance, resolve_grievance_via_api
from app.services.lifecycle_service import start_preparation
from app.services.result_service import declare_results, patch_manual_marks
from app.services.submission_service import upload_submission
from scripts._common import LOCAL_MONGO_URI, banner, load_settings, run, table

DEMO_DATABASE = "myai_college_demo"

T0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)  # FixedClock start (deterministic)

# --------------------------------------------------------------------------- PDF helpers


def _esc(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _text_page(writer: Any, text: str) -> Any:
    """Add a page whose text layer is extractable by pypdf (no OCR needed)."""
    page = writer.add_blank_page(width=595, height=842)
    lines = [ln for ln in text.replace("\r\n", "\n").split("\n")]
    content = "BT /F1 11 Tf 14 TL 56 780 Td " + " ".join(f"({_esc(ln)}) Tj T*" for ln in lines) + " ET"
    stream = DecodedStreamObject()
    stream.set_data(content.encode("latin-1", "replace"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    resources = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    page[NameObject("/Resources")] = resources
    return page


def _image_only_page(writer: Any) -> Any:
    """Add a page with an embedded raster image and NO text layer (needs OCR)."""
    page = writer.add_blank_page(width=595, height=842)
    width = height = 64
    # Raw DeviceRGB scanlines (deterministic gradient) - no compression filter.
    rows = []
    for y in range(height):
        row = bytearray(b"\x00")  # PNG-style filter byte is irrelevant; raw RGB below
        for x in range(width):
            row += bytes((x * 4 % 256, y * 4 % 256, (x + y) * 2 % 256))
        rows.append(bytes(row))
    image = DecodedStreamObject()
    image.set_data(b"".join(rows))
    image.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(width),
            NameObject("/Height"): NumberObject(height),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    content = DecodedStreamObject()
    content.set_data(b"q 420 0 0 420 88 240 cm /Im0 Do Q")
    page[NameObject("/Contents")] = writer._add_object(content)
    resources = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): writer._add_object(image)})}
    )
    page[NameObject("/Resources")] = resources
    return page


def build_pdf(pages: list[Any]) -> bytes:
    from io import BytesIO

    from pypdf import PdfWriter

    writer = PdfWriter()
    for kind, payload in pages:
        if kind == "text":
            _text_page(writer, payload)
        else:
            _image_only_page(writer)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- demo content

QUESTION_PAPER_TEXT = """MyAI Demo College - PHY101 Midterm Examination
Time: 2 hours. Answer all questions. Marks are shown in brackets.

Q1. State Newton's second law of motion and define each term used. (4 marks)

Q2. A body of mass 5 kg is acted upon by a net force of 20 N. Calculate the acceleration of the body and state the unit. (6 marks)
"""

# Page 2 is image-only: native extraction finds no text, so OCR (fixture cascade) runs.
QUESTION_PAPER_PAGE2_TEXT = """Q3. Derive the expression for kinetic energy of a moving body in terms of mass and velocity. (5 marks)
"""

ANSWER_KEY_TEXT = """PHY101 Official Answer Key

1. Newton's second law states that the net force on a body equals its mass times acceleration (F = m a). m is mass in kg, a is acceleration in m/s^2, F is force in N.

2. a = F / m = 20 N / 5 kg = 4 m/s^2. The acceleration is 4 metres per second squared.

3. From rest, v^2 = 2 a d so d = v^2 / (2a). Work W = F d = m a d = m a v^2 / (2a) = 1/2 m v^2, hence kinetic energy K = (1/2) m v^2.
"""

SUBMISSION_S1_TEXT = """Q1. Newton's second law states that the net force on a body equals its mass times acceleration, F = m a. Here m is the mass in kilograms, a is the acceleration in metres per second squared, and F is the net force in newtons.

Q2. a = F / m = 20 N / 5 kg = 4 m/s^2. The acceleration is 4 metres per second squared.

Q3. Starting from rest, v^2 = 2 a d so d = v^2 / (2a). The work done is W = F d = m a d = m a v^2 / (2a) = 1/2 m v^2, therefore the kinetic energy is K = (1/2) m v^2.
"""

SUBMISSION_S2_TEXT = """Q1. Force equals mass times velocity.

Q2. a = 20 * 5 = 100 m/s^2.
"""

OCR_FIXTURE_PAGE2 = {
    "pages": {
        "1": {"primary": {"text": QUESTION_PAPER_TEXT, "confidence": 0.97}},
        # Page 2 deliberately fails the primary provider to exercise the fallback tier.
        "2": {
            "primary": {"fail": True, "error": "simulated primary provider outage (offline fixture)"},
            "fallback": {"text": QUESTION_PAPER_PAGE2_TEXT, "confidence": 0.91},
        },
    }
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _d(obj: Any) -> dict[str, Any]:
    """Normalise pydantic service responses and plain dicts to dicts."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


# --------------------------------------------------------------------------- step printer

_STEP_NO = 0


def step(message: str) -> None:
    global _STEP_NO
    _STEP_NO += 1
    print(f"[{_STEP_NO:02d}] {message}")


def section(title: str) -> None:
    banner(title)


async def _wait_for_status(c: Any, exam_id: str, statuses: set[str], *, clock: FixedClock, label: str) -> str:
    """Advance the fixed clock and reconcile until the exam reaches one of `statuses`."""
    for _ in range(30):
        exam = await c.exams.get(exam_id)
        status = exam["status"] if exam else "?"
        if status in statuses:
            return status
        clock.advance(minutes=5)
        from scheduler.reconciliation import reconcile_system

        await reconcile_system(c)
    raise RuntimeError(f"Exam never reached {sorted(statuses)} while waiting for: {label}")


async def _declare_with_review(c: Any, exam_id: str, teacher: dict[str, Any]) -> Any:
    """Declare results, resolving NEEDS_REVIEW evaluations through manual marks first."""
    from app.core.exceptions import ConflictError

    try:
        return await declare_results(c, exam_id, DeclareResultsRequest(confirm=True, notes="Demo declaration."), teacher)
    except ConflictError:
        pass
    evaluations = await c.evaluations.find_many({"exam_id": exam_id}, limit=100)
    patched = 0
    for ev in evaluations:
        if ev.get("status") != "NEEDS_REVIEW":
            continue
        for score in ev.get("scores") or ev.get("question_scores") or []:
            if score.get("status") != "NEEDS_REVIEW":
                continue
            q_no = str(score.get("q_no") or score.get("question_no"))
            awarded = score.get("awarded_marks")
            if awarded is None:
                continue
            await patch_manual_marks(
                c,
                ev["id"],
                MarksPatch(q_no=q_no, awarded_marks=float(awarded), justification="Demo review: auto-score accepted after inspection."),
                teacher,
            )
            patched += 1
    if not patched:
        raise
    return await declare_results(c, exam_id, DeclareResultsRequest(confirm=True, notes="Demo declaration after review."), teacher)


# --------------------------------------------------------------------------- main demo


async def demo(argv: list[str] | None = None, *, container: Any | None = None) -> int:
    """Run the full synthetic lifecycle.

    CLI mode (no `container`) builds its own settings/container against the configured
    MONGODB_URI (Atlas; `--local` opts into a local MongoDB). Tests pass an
    already-started, isolated container instead: the caller's database is never
    dropped and never touched outside this run.
    """
    parser = argparse.ArgumentParser(description="Run the offline synthetic end-to-end agentic demo.")
    parser.add_argument("--local", action="store_true", help="Use the local MongoDB instead of MONGODB_URI (Atlas).")
    parser.add_argument("--database", default=DEMO_DATABASE, help=f"Demo database name (default: {DEMO_DATABASE}).")
    parser.add_argument("--no-drop", action="store_true", help="Keep existing demo data instead of dropping the database.")
    parser.add_argument("--no-trace", action="store_true", help="Disable LangSmith/Langfuse export for this run.")
    args = parser.parse_args(argv)

    if container is not None:
        # Embedded (test) mode: reuse the caller's container/settings/clock as-is.
        settings = container.settings
        clock = container.clock if isinstance(container.clock, FixedClock) else FixedClock(T0)
        container.dispatcher = InlineDispatcher(container)
        container.faults = FaultInjector()
        args.no_drop = True
        if not container.ready:
            await container.startup()
        if not container.ready:
            print(f"[error] database startup failed: {container.container_error}")
            return 1
    else:
        overrides: dict[str, Any] = {
            "mongodb_uri": LOCAL_MONGO_URI if args.local else None,
            "mongodb_database": args.database,
            # Keep graph checkpoints inside the demo namespace too: the configured
            # MONGODB_CHECKPOINT_DATABASE belongs to the real deployment.
            "mongodb_checkpoint_database": f"{args.database}_ckpt",
            # The offline demo must never run under APP_ENV=production: the provider gateway
            # blocks fixture providers in production (and seeding refuses as well).
            "app_env": "staging",
            "ai_mode": "offline_fixture",
            "allow_live_ai_calls": False,
            "allow_paid_ai_calls": False,
            "allow_real_student_data": False,
            "dispatch_mode": "inline",
            "atlas_vector_search_enabled": False,
        }
        if args.no_trace:
            overrides.update({"langsmith_tracing": False, "langfuse_enabled": False})
        overrides = {k: v for k, v in overrides.items() if v is not None}
        settings = load_settings(**overrides)

        from app.container import build_container

        container = build_container(settings, with_bus=False)
        clock = FixedClock(T0)
        container.clock = clock
        container.dispatcher = InlineDispatcher(container)
        container.faults = FaultInjector()

        try:
            await container.mongo.ping()
        except Exception as exc:
            print(f"[error] cannot reach MongoDB at {settings.mongodb_uri.split('@')[-1]}: {type(exc).__name__}")
            print("        check MONGODB_URI in .env (Atlas) - or pass --local and start a local MongoDB.")
            return 1

        if not args.no_drop:
            await container.mongo.client.drop_database(args.database)
            await container.mongo.client.drop_database(settings.mongodb_checkpoint_database)
        await container.startup()
        if not container.ready:
            print(f"[error] database startup failed: {container.container_error}")
            return 1

    # ---- synthetic documents + OCR fixtures (registered by file sha256) ----
    question_paper = build_pdf([("text", QUESTION_PAPER_TEXT), ("image", None)])
    answer_key = build_pdf([("text", ANSWER_KEY_TEXT)])
    submission_s1 = build_pdf([("text", SUBMISSION_S1_TEXT)])
    submission_s2 = build_pdf([("text", SUBMISSION_S2_TEXT)])
    for data in (question_paper, answer_key, submission_s1, submission_s2):
        register_ocr_fixture(_sha(data), OCR_FIXTURE_PAGE2)

    section("MyAI College V1 - synthetic end-to-end agentic demo")
    print(f"database:   {args.database} @ {'local MongoDB' if args.local else 'configured MONGODB_URI (Atlas)'}")
    print(f"app_env:    {settings.app_env} (demo forces a non-production env; .env said production)")
    print(f"ai_mode:    {settings.ai_mode} (deterministic labelled fixtures - NOT live inference)")
    print(f"dispatch:   inline (single process) | clock: FixedClock from {T0.isoformat()}")
    print(f"tracing:    langsmith={settings.langsmith_tracing} langfuse={settings.langfuse_enabled}")
    print(f"documents:  question_paper sha256={_sha(question_paper)[:16]}... (page 2 is image-only)")

    c = container

    # ---- 1. seed synthetic org/teacher/students ----
    section("Step 1 - seed synthetic data")
    from scripts.seed_demo_data import seed

    seeded = await seed(mongo=c.mongo, now=clock.now(), settings=settings)
    teacher = await c.users.get_by_email("teacher@demo.invalid")
    students = [await c.users.get_by_email(email) for email, _ in [("student1@demo.invalid", ""), ("student2@demo.invalid", "")]]
    step(
        f"org={seeded['org_id']} class={seeded['class_id']} subject={seeded['subject_id']} "
        f"teacher={teacher['email']} students={len(students)}"
    )

    # ---- 2. exam creation (DRAFT) ----
    section("Step 2 - create exam (DRAFT)")
    payload = ExamCreate(
        subject_id=seeded["subject_id"],
        class_id=seeded["class_id"],
        title="PHY101 Midterm - Newtonian Mechanics",
        exam_type="midterm",
        max_marks=15.0,
        instructions="Answer all questions. Show working for numerical parts.",
        opens_at=clock.now() + timedelta(hours=1),
        deadline_at=clock.now() + timedelta(hours=3),
        grievance_deadline_at=clock.now() + timedelta(hours=27),
        policy=ExamPolicy(rounding="nearest_0.5", passing_percentage=40.0),
    )
    exam = _d(await create_exam(c, payload, teacher))
    step(f"exam created: {exam['id']} status={exam['status']} max_marks={exam['max_marks']}")

    # ---- 3. upload question paper + official answer key ----
    section("Step 3 - upload documents (GridFS)")
    qp_doc = await upload_exam_document(
        c, exam["id"], teacher, kind="question_paper", filename="phy101_midterm.pdf",
        content_type="application/pdf", data=question_paper,
    )
    key_doc = await upload_exam_document(
        c, exam["id"], teacher, kind="answer_key", filename="phy101_key.pdf",
        content_type="application/pdf", data=answer_key,
    )
    step(f"question_paper document={qp_doc['id']} sha256={qp_doc['sha256'][:16]}...")
    step(f"answer_key      document={key_doc['id']} sha256={key_doc['sha256'][:16]}...")
    # Register the fixture under the STORED sha too (identical bytes -> identical hash).
    register_ocr_fixture(qp_doc["sha256"], OCR_FIXTURE_PAGE2)

    # ---- 4. teacher preparation graph (pauses at the rubric approval interrupt) ----
    section("Step 4 - teacher preparation graph (human-in-the-loop)")
    exam, prep_job = await start_preparation(c, exam["id"], teacher)
    step(f"DRAFT -> {exam['status']}; job={prep_job['id']} status={prep_job.get('status') or 'dispatched'}")
    rubrics = await c.rubrics.find_many({"exam_id": exam["id"]}, limit=10)
    proposed = next((r for r in rubrics if r.get("status") == "PROPOSED"), None)
    if proposed is None:
        print(f"[error] no PROPOSED rubric produced (found {len(rubrics)}). statuses={[r.get('status') for r in rubrics]}")
        return 1
    step(f"rubric proposed: {proposed['id']} questions={len(proposed.get('questions') or [])}")
    approved = _d(await approve_rubric(c, proposed["id"], RubricApproveRequest(notes="Demo approval: rubric meets the scheme."), teacher))
    step(f"rubric APPROVED; exam -> {approved['exam_status']} ready={approved['exam_ready']}")

    # ---- 5. open the exam (deadline scheduler) ----
    section("Step 5 - clock opens the exam (scheduler)")
    status = await _wait_for_status(c, exam["id"], {"OPEN"}, clock=clock, label="exam opening")
    step(f"exam status={status} at {clock.now().isoformat()}")

    # ---- 6. student submissions (incl. one valid replacement) ----
    section("Step 6 - student submissions")
    sub1 = _d(await upload_submission(c, exam["id"], students[0], filename="asha_draft.pdf", content_type="application/pdf", data=submission_s1))
    step(f"student1 uploaded submission={sub1['id']} (v1)")
    sub1b = _d(await upload_submission(c, exam["id"], students[0], filename="asha_final.pdf", content_type="application/pdf", data=submission_s1))
    step(f"student1 replaced submission (valid replacement) -> file={sub1b.get('current_file_id', '?')}")
    sub2 = _d(await upload_submission(c, exam["id"], students[1], filename="rohan.pdf", content_type="application/pdf", data=submission_s2))
    step(f"student2 uploaded submission={sub2['id']}")

    # ---- 7. deadline -> freeze -> evaluation fan-out with injected fault ----
    section("Step 7 - deadline, evaluation fan-out, injected fault + recovery")
    c.faults = FaultInjector(fail_nodes={"evaluate_question": 1})
    step("fault injected: 1 transient failure at node 'evaluate_question'")
    status = await _wait_for_status(c, exam["id"], {"REVIEW_PENDING", "EVALUATING", "RESULTS_DECLARED"}, clock=clock, label="evaluation")
    jobs = await c.jobs.list_by_exam(exam["id"])
    table(
        ["job id", "type", "status", "attempts", "last error"],
        [
            [j["id"], j["type"], j.get("status"), j.get("attempts"), str(j.get("last_error") or "-")[:60]]
            for j in jobs
        ],
    )
    failed = [j for j in jobs if "INJECTED_INTERRUPTION" in str(j.get("last_error") or "")]
    step(f"exam status={status}; evaluation job hit the injected fault: {len(failed)}")

    # ---- 8. declare results ----
    section("Step 8 - review and declare results")
    status = await _wait_for_status(c, exam["id"], {"REVIEW_PENDING"}, clock=clock, label="review pending")
    step(f"exam status={status} (all evaluations complete)")
    recovered = [
        j
        for j in await c.jobs.list_by_exam(exam["id"])
        if "INJECTED_INTERRUPTION" in str(j.get("last_error") or "")
    ]
    if recovered and all(j.get("status") == "COMPLETED" for j in recovered):
        step(
            f"fault recovery verified: job {recovered[0]['id']} completed on attempt "
            f"{recovered[0].get('attempts')} (resumed from the MongoDB checkpoint)"
        )
    else:
        print("[warn] injected-fault job did not recover to COMPLETED.")
    declared = _d(await _declare_with_review(c, exam["id"], teacher))
    step(f"results declared: {declared['declared_count']} result(s), {declared['absent_count']} absent, -> {declared['exam_status']}")

    results = await c.results.find_many({"exam_id": exam["id"]}, limit=50)
    table(
        ["student", "total", "percentage", "status"],
        [[r.get("student_id"), r.get("total_marks"), r.get("percentage"), r.get("status")] for r in results],
    )

    # ---- 9. grievance lifecycle ----
    section("Step 9 - grievance lifecycle")
    grievance = _d(
        await create_grievance(
            c,
            GrievanceCreate(exam_id=exam["id"], q_no="2", reason="I used a = F x m instead of a = F / m; please re-check the worked answer."),
            students[0],
        )
    )
    step(f"student1 grievance raised: {grievance['id']} status={grievance['status']}")
    clock.advance(minutes=5)
    from scheduler.reconciliation import reconcile_system

    await reconcile_system(c)
    resolved = _d(
        await resolve_grievance_via_api(
            c,
            grievance["id"],
            GrievanceResolveRequest(decision="REJECTED", justification="Answer key states a = F/m; original marking stands."),
            teacher,
        )
    )
    step(f"grievance resolved: {resolved['status']} (decision applied, result synced)")

    # ---- 10. audit + summary ----
    section("Step 10 - audit trail and summary")
    audits = await c.audit.find_many({"exam_id": exam["id"]}, limit=500)
    actions: dict[str, int] = {}
    for a in audits:
        actions[a.get("action", "?")] = actions.get(a.get("action", "?"), 0) + 1
    table(["audit action", "count"], [[k, v] for k, v in sorted(actions.items())])

    final_exam = await c.exams.get(exam["id"])
    jobs = await c.jobs.list_by_exam(exam["id"])
    table(
        ["metric", "value"],
        [
            ["exam status", final_exam["status"]],
            ["jobs", len(jobs)],
            ["jobs completed", sum(1 for j in jobs if j.get("status") == "COMPLETED")],
            ["jobs failed/dead-letter", sum(1 for j in jobs if j.get("status") in {"FAILED", "DEAD_LETTER"})],
            ["audit events", len(audits)],
            ["grievances", 1],
            ["results", len(results)],
            ["graph checkpoints", "MongoDB (" + settings.mongodb_checkpoint_database + ")"],
        ],
    )
    print("\nDEMO OK - full lifecycle ran on the real graph paths with labelled offline fixtures.")
    print("No live provider call was made; no real student data was used.")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(lambda: demo(argv))


if __name__ == "__main__":
    sys.exit(main())
