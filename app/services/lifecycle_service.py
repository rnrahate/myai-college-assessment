"""Exam lifecycle: atomic transitions, deadline open/close, evaluation fan-out, review gate, archive.

State machine: DRAFT -> PREPARING -> READY -> OPEN -> CLOSED -> EVALUATING -> REVIEW_PENDING
               -> RESULTS_DECLARED -> GRIEVANCE_PERIOD -> ARCHIVED

All transitions are conditional updates (`ExamRepository.transition`) so concurrent
open/close/archive ticks cannot both succeed. Jobs and evaluation runs are created with
idempotency keys, so a scheduler re-running after a crash never duplicates work.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from app.core.exceptions import (
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationAppError,
)
from app.core.ids import new_id
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.services.access import ensure_teacher_owns_exam, get_exam_for_user, user_id
from app.services.job_service import dispatch_job, enqueue_job

logger = get_logger(__name__)

_CHECKPOINT_COLLECTIONS = ("checkpoints", "checkpoint_writes", "checkpoint_blobs")


# --------------------------------------------------------------------------- helpers
async def notify(
    c: Any,
    *,
    user_id: str,
    org_id: str | None,
    notification_type: str,
    title: str,
    body: str,
    now: datetime,
    dedupe_key: str,
    data: dict[str, Any] | None = None,
) -> bool:
    """Create an in-app notification once per dedupe key. Re-delivery is idempotent."""
    if not user_id:
        return False
    _doc, created = await c.notifications.create_idempotent(
        {
            "user_id": user_id,
            "org_id": org_id,
            "type": notification_type,
            "title": title[:200],
            "body": body[:2000],
            "data": data or {},
            "read": False,
            "read_at": None,
            "dedupe_key": dedupe_key,
            "created_at": now,
        }
    )
    return created


async def _audit(
    c: Any,
    action: str,
    *,
    exam: dict[str, Any] | None = None,
    actor: dict[str, Any] | None = None,
    now: datetime,
    resource_type: str = "exam",
    resource_id: str | None = None,
    org_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    await c.audit.log(
        action=action,
        org_id=org_id or (exam or {}).get("org_id"),
        actor_id=(actor or {}).get("id"),
        actor_role=(actor or {}).get("role") or ("system" if actor is None else None),
        resource_type=resource_type,
        resource_id=resource_id or (exam or {}).get("id"),
        exam_id=(exam or {}).get("id"),
        timestamp=now,
        metadata=metadata or {},
    )


async def transition_exam(
    c: Any,
    exam_id: str,
    to_status: str,
    *,
    now: datetime,
    allowed_from: list[str] | None = None,
    fields: dict[str, Any] | None = None,
    actor: dict[str, Any] | None = None,
    action: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and atomically apply one lifecycle transition."""
    exam = await c.exams.get(exam_id)
    if not exam:
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    current = exam["status"]
    if allowed_from is not None and current not in allowed_from:
        raise InvalidStateTransitionError(
            f"Illegal exam state for transition to {to_status}.",
            details={"from": current, "to": to_status, "allowed_from": sorted(allowed_from)},
        )
    lc.assert_transition(current, to_status)
    updated = await c.exams.transition(
        exam_id,
        allowed_from=[current],
        to_status=to_status,
        now=now,
        fields=fields,
    )
    if updated is None:
        fresh = await c.exams.get(exam_id)
        raise ConflictError(
            "Exam state changed concurrently; please retry.",
            code="EXAM_STATE_CONFLICT",
            details={"expected_from": current, "to": to_status, "current": (fresh or {}).get("status")},
        )
    await _audit(
        c,
        action or f"exam.transition.{to_status.lower()}",
        exam=updated,
        actor=actor,
        now=now,
        metadata={"from": current, "to": to_status, **(metadata or {})},
    )
    return updated


# --------------------------------------------------------------------------- teacher preparation
async def start_preparation(c: Any, exam_id: str, user: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """DRAFT -> PREPARING and enqueue the teacher preparation graph job immediately."""
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] != lc.DRAFT:
        raise InvalidStateTransitionError(
            "Teacher preparation can only start from DRAFT.",
            details={"status": exam["status"]},
        )
    if not exam.get("question_paper_document_id"):
        raise ValidationAppError("Upload the question paper before starting preparation.", code="QUESTION_PAPER_REQUIRED")
    now = c.clock.now()
    updated = await transition_exam(
        c,
        exam_id,
        lc.PREPARING,
        now=now,
        allowed_from=[lc.DRAFT],
        fields={"preparation_started_at": now},
        actor=user,
        action="exam.preparation_started",
    )
    job, _created = await enqueue_job(
        c,
        org_id=updated["org_id"],
        exam_id=exam_id,
        job_type="teacher_preparation",
        ref_id=exam_id,
        # Per-start key: after a terminal failure the exam rolls back to DRAFT
        # (see ai_engine.jobs.handlers._recover_failed_preparation), and the next
        # start must create a fresh job instead of resurrecting the dead one.
        # Concurrent starts are already serialized by the DRAFT->PREPARING transition.
        idempotency_key=f"teacher_prep:{exam_id}:{new_id('run')}",
        created_by=user_id(user),
        payload={"exam_id": exam_id},
        now=now,
        workflow_id=f"teacher:{exam_id}",
    )
    await c.exams.update_fields(exam_id, {"preparation_job_id": job["id"]}, now)
    # A fresh preparation must not resume a previous run's checkpoint: the thread id
    # is deterministic (teacher:{exam_id}), so without this purge a re-preparation
    # after a replacement upload would re-run format_questions against the OLD
    # extraction. Retries of the SAME job still resume normally (purge happens only here).
    try:
        for name in _CHECKPOINT_COLLECTIONS:
            await c.mongo.checkpoint_db[name].delete_many({"thread_id": f"teacher:{exam_id}"})
    except Exception as exc:  # cleanup is fail-soft, mirroring _purge_exam_artifacts
        logger.warning("preparation_checkpoint_cleanup_failed", exam_id=exam_id, exc_type=type(exc).__name__)
    await dispatch_job(c, job)
    fresh_exam = await c.exams.get(exam_id) or updated
    fresh_job = await c.jobs.get(job["id"]) or job
    return fresh_exam, fresh_job


# --------------------------------------------------------------------------- opening / closing
async def open_due_exams(c: Any, now: datetime) -> list[str]:
    """READY exams whose opening time has arrived become OPEN (and close immediately if overdue)."""
    opened_ids: list[str] = []
    for exam in await c.exams.list_due_to_open(now):
        if exam.get("status") != lc.READY:
            continue
        updated = await c.exams.transition(
            exam["id"],
            allowed_from=[lc.READY],
            to_status=lc.OPEN,
            now=now,
            fields={"opened_at": now},
        )
        if updated is None:
            continue
        opened_ids.append(exam["id"])
        await _audit(
            c,
            "exam.opened",
            exam=updated,
            actor=None,
            now=now,
            metadata={"opens_at": exam["opens_at"].isoformat() if exam.get("opens_at") else None},
        )
        if exam.get("deadline_at") and exam["deadline_at"] <= now:
            await close_exam(c, exam["id"], now=now, actor=None)
    return opened_ids


async def close_overdue_exams(c: Any, now: datetime) -> list[str]:
    closed: list[str] = []
    for exam in await c.exams.list_overdue(now):
        result = await close_exam(c, exam["id"], now=now, actor=None)
        if result and result.get("status") in {lc.CLOSED, lc.EVALUATING, lc.REVIEW_PENDING, lc.RESULTS_DECLARED, lc.GRIEVANCE_PERIOD}:
            closed.append(exam["id"])
    return closed


async def close_exam(c: Any, exam_id: str, *, now: datetime, actor: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """OPEN -> CLOSED: freeze each student's latest valid submission, record absentees, start evaluation.

    Idempotent: closing an already-closed exam only retries the evaluation fan-out.
    """
    exam = await c.exams.get(exam_id)
    if not exam:
        return None
    if exam["status"] == lc.OPEN:
        subs = await c.submissions.list_by_exam(exam_id)
        for sub in subs:
            if sub.get("status") != "ACTIVE":
                continue
            frozen = await c.submissions.freeze(sub["id"], now)
            if frozen and (frozen.get("frozen_version") or 0) > 0 and frozen.get("current_file_id"):
                await c.attendance.record(
                    org_id=exam["org_id"], exam_id=exam_id, student_id=sub["student_id"], status="PRESENT", now=now
                )
            elif frozen:
                await c.attendance.record(
                    org_id=exam["org_id"], exam_id=exam_id, student_id=sub["student_id"], status="ABSENT", now=now
                )
        # Absent students are those enrolled with no valid frozen submission.
        enrolled = await c.enrollments.list_student_ids(exam["class_id"])
        subs = await c.submissions.list_by_exam(exam_id)
        by_student = {s["student_id"]: s for s in subs}
        for student in enrolled:
            sub = by_student.get(student)
            if not sub or not sub.get("current_file_id") or (sub.get("frozen_version") or 0) <= 0:
                await c.attendance.record(
                    org_id=exam["org_id"], exam_id=exam_id, student_id=student, status="ABSENT", now=now
                )
        updated = await c.exams.transition(
            exam_id,
            allowed_from=[lc.OPEN],
            to_status=lc.CLOSED,
            now=now,
            fields={"closed_at": now},
        )
        if updated is None:
            # A concurrent closer won; continue with whatever is persisted.
            exam = await c.exams.get(exam_id) or exam
        else:
            exam = updated
            await _audit(
                c,
                "exam.closed",
                exam=updated,
                actor=actor,
                now=now,
                metadata={
                    "deadline_at": updated["deadline_at"].isoformat() if updated.get("deadline_at") else None,
                    "frozen_submissions": sum(
                        1
                        for s in subs
                        if s.get("status") == "FROZEN" and (s.get("frozen_version") or 0) > 0 and s.get("current_file_id")
                    ),
                },
            )
    # Keep the fan-out idempotent for recovery: CLOSED -> EVALUATING, EVALUATING -> ensure jobs exist.
    if exam["status"] in {lc.CLOSED, lc.EVALUATING}:
        try:
            await start_evaluation(c, exam, now=now)
        except Exception as exc:  # remains CLOSED/EVALUATING; scheduler reconciliation retries
            logger.error("evaluation_fanout_failed", exam_id=exam_id, exc_type=type(exc).__name__)
    return await c.exams.get(exam_id)


async def start_evaluation(c: Any, exam: dict[str, Any], *, now: datetime) -> dict[str, Any] | None:
    """CLOSED -> EVALUATING and create one evaluation run + job per valid frozen submission (idempotent)."""
    exam_id = exam["id"]
    if exam.get("status") == lc.CLOSED:
        updated = await c.exams.transition(
            exam_id,
            allowed_from=[lc.CLOSED],
            to_status=lc.EVALUATING,
            now=now,
            fields={"evaluating_started_at": now},
        )
        if updated is None:
            return await c.exams.get(exam_id)
        exam = updated
        await _audit(c, "exam.evaluating", exam=exam, actor=None, now=now)
    elif exam.get("status") != lc.EVALUATING:
        return exam

    if not exam.get("active_rubric_id"):
        raise ValidationAppError(
            "Cannot evaluate an exam without an approved rubric.",
            code="RUBRIC_NOT_APPROVED",
            details={"exam_id": exam_id},
        )

    enrolled = set(await c.enrollments.list_student_ids(exam["class_id"]))
    submissions = await c.submissions.list_by_exam(exam_id)
    created_jobs: list[dict[str, Any]] = []
    for sub in submissions:
        if sub["student_id"] not in enrolled:
            continue
        if sub.get("status") != "FROZEN" or not sub.get("current_file_id") or (sub.get("frozen_version") or 0) <= 0:
            continue
        job, created = await _ensure_evaluation_job(c, exam, sub, now=now)
        if created and job is not None:
            created_jobs.append(job)
    for job in created_jobs:
        await dispatch_job(c, job)
    await maybe_mark_review_pending(c, exam_id, now)
    return await c.exams.get(exam_id)


async def _ensure_evaluation_job(c: Any, exam: dict[str, Any], sub: dict[str, Any], *, now: datetime) -> tuple[dict[str, Any] | None, bool]:
    """Create the idempotent evaluation run, evaluation record and job for one frozen submission."""
    version = int(sub.get("frozen_version") or 0)
    submission_id = sub["id"]
    run_key = f"eval:{submission_id}:v{version}"
    run, _run_created = await c.runs.create_idempotent(
        {
            "org_id": exam["org_id"],
            "exam_id": exam["id"],
            "submission_id": submission_id,
            "student_id": sub["student_id"],
            "student_version": version,
            "rubric_id": exam.get("active_rubric_id"),
            "rubric_version": int(exam.get("rubric_version") or 0),
            "questions_version": int(exam.get("questions_version") or 0),
            "knowledge_version": int(exam.get("knowledge_version") or 0),
            "idempotency_key": run_key,
            "status": "PENDING",
            "created_at": now,
            "updated_at": now,
        }
    )
    evaluation = await c.evaluations.get_by_run(run["id"])
    if evaluation is None:
        evaluation = await c.evaluations.create(
            {
                "org_id": exam["org_id"],
                "exam_id": exam["id"],
                "submission_id": submission_id,
                "student_id": sub["student_id"],
                "evaluation_run_id": run["id"],
                "status": "PENDING",
                "total_marks": 0.0,
                "max_marks": float(exam.get("max_marks") or 0.0),
                "percentage": 0.0,
                "question_scores": [],
                "flags": [],
                "overall_feedback": "",
                "rubric_id": exam.get("active_rubric_id"),
                "rubric_version": int(exam.get("rubric_version") or 0),
                "questions_version": int(exam.get("questions_version") or 0),
                "knowledge_version": int(exam.get("knowledge_version") or 0),
                "grading_mode": c.settings.ai_mode,
                "created_at": now,
                "updated_at": now,
            }
        )
    job, job_created = await enqueue_job(
        c,
        org_id=exam["org_id"],
        exam_id=exam["id"],
        job_type="evaluate_submission",
        ref_id=run["id"],
        idempotency_key=f"job:{run_key}",
        created_by=None,
        payload={
            "exam_id": exam["id"],
            "evaluation_id": evaluation["id"],
            "evaluation_run_id": run["id"],
            "submission_id": submission_id,
            "student_id": sub["student_id"],
            "document_id": sub.get("current_document_id"),
        },
        now=now,
        workflow_id=f"eval:{run['id']}",
    )
    if not run.get("job_id") or not run.get("evaluation_id"):
        await c.runs.col.update_one(
            {"_id": run["id"]},
            {"$set": {"job_id": job["id"], "evaluation_id": evaluation["id"], "updated_at": now}},
        )
    if not evaluation.get("job_id"):
        await c.evaluations.update_fields(evaluation["id"], {"job_id": job["id"]}, now)
    return (job if job_created else None), job_created


# --------------------------------------------------------------------------- review gate
async def maybe_mark_review_pending(c: Any, exam_id: str, now: datetime | None = None) -> bool:
    """EVALUATING -> REVIEW_PENDING once every valid frozen submission has a terminal evaluation run."""
    exam = await c.exams.get(exam_id)
    if not exam or exam.get("status") != lc.EVALUATING:
        return False
    now = now or c.clock.now()
    subs = await c.submissions.list_by_exam(exam_id)
    enrolled = set(await c.enrollments.list_student_ids(exam["class_id"]))
    valid = [
        s
        for s in subs
        if s["student_id"] in enrolled
        and s.get("status") == "FROZEN"
        and s.get("current_file_id")
        and (s.get("frozen_version") or 0) > 0
    ]
    for sub in valid:
        run = await c.runs.get_by_submission(sub["id"])
        if not run or run.get("status") not in {"COMPLETED", "NEEDS_REVIEW"}:
            return False
        evaluation = await c.evaluations.get_by_run(run["id"])
        if not evaluation or not evaluation.get("feedback_completed_at"):
            return False
    updated = await c.exams.transition(
        exam_id,
        allowed_from=[lc.EVALUATING],
        to_status=lc.REVIEW_PENDING,
        now=now,
        fields={"review_pending_at": now},
    )
    if updated is None:
        return False
    await _audit(
        c,
        "exam.review_pending",
        exam=updated,
        actor=None,
        now=now,
        metadata={"evaluated_submissions": len(valid)},
    )
    teacher = updated.get("created_by")
    if teacher:
        await notify(
            c,
            user_id=teacher,
            org_id=updated["org_id"],
            notification_type="review_pending",
            title=f"Evaluation ready for review: {updated['title']}",
            body=(
                f"{len(valid)} submission(s) have been evaluated. Review flagged answers and declare results "
                "when ready. Results are never published automatically."
            ),
            now=now,
            dedupe_key=f"review_pending:{exam_id}",
            data={"exam_id": exam_id},
        )
    return True


# --------------------------------------------------------------------------- archive / deletion
async def _purge_exam_artifacts(c: Any, exam: dict[str, Any], now: datetime) -> dict[str, int]:
    """Remove raw files, knowledge chunks, extracted answers, caches and checkpoints. Results/audit retained."""
    exam_id = exam["id"]
    deleted_files = 0
    docs = await c.documents.list_by_exam(exam_id)
    for doc in docs:
        file_id = doc.get("file_id")
        if file_id and await c.gridfs.delete(file_id):
            deleted_files += 1
        if doc.get("status") != "DELETED":
            await c.documents.mark_deleted(doc["id"], now)
    deleted_chunks = await c.knowledge.delete_for_exam(exam_id)
    await c.extracted_answers.col.delete_many({"exam_id": exam_id})
    await c.artifacts.col.delete_many({"exam_id": exam_id})
    await c.tavily_cache.col.delete_many({"value.exam_id": exam_id})

    # Checkpoints for every thread belonging to this exam.
    threads = [f"teacher:{exam_id}"]
    runs = await c.runs.get_by_exam(exam_id)
    threads.extend(f"eval:{r['id']}" for r in runs)
    grievances = await c.grievances.list_for_exam(exam_id)
    threads.extend(f"grievance:{g['id']}" for g in grievances)
    deleted_checkpoints = 0
    try:
        for name in _CHECKPOINT_COLLECTIONS:
            res = await c.mongo.checkpoint_db[name].delete_many({"thread_id": {"$in": threads}})
            deleted_checkpoints += int(res.deleted_count)
    except Exception as exc:  # cleanup failures are recorded and retried by re-running archive cleanup
        logger.warning("checkpoint_cleanup_failed", exam_id=exam_id, exc_type=type(exc).__name__)

    for run in runs:
        await c.runs.mark_deleted(run["id"], now)
    retained_results = await c.results.mark_deleted(exam_id, now)
    return {
        "deleted_files": deleted_files,
        "deleted_chunks": deleted_chunks,
        "deleted_checkpoints": deleted_checkpoints,
        "retained_results": retained_results,
    }


async def archive_exam(
    c: Any,
    exam_id: str,
    *,
    user: dict[str, Any] | None = None,
    now: datetime | None = None,
    notes: str = "",
    automatic: bool = False,
) -> dict[str, Any]:
    """Archive an exam after its grievance window when no open grievances remain (idempotent)."""
    now = now or c.clock.now()
    exam = await get_exam_for_user(c, exam_id, user) if user is not None else await c.exams.get(exam_id)
    if not exam:
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    if user is not None:
        await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] == lc.ARCHIVED:
        return {
            "exam_id": exam_id,
            "status": lc.ARCHIVED,
            "deleted_files": 0,
            "deleted_chunks": 0,
            "deleted_checkpoints": 0,
            "retained_results": await c.results.count({"exam_id": exam_id}),
            "audit_recorded": True,
        }
    if exam["status"] not in {lc.GRIEVANCE_PERIOD, lc.RESULTS_DECLARED}:
        raise InvalidStateTransitionError(
            "Only exams in GRIEVANCE_PERIOD (or RESULTS_DECLARED past their window) can be archived.",
            details={"status": exam["status"]},
        )
    deadline = exam.get("grievance_deadline_at")
    if deadline and now < deadline:
        raise ConflictError(
            "The grievance period has not ended yet.",
            code="GRIEVANCE_PERIOD_OPEN",
            details={"grievance_deadline_at": deadline.isoformat()},
        )
    open_grievances = await c.grievances.list_open_for_exam(exam_id)
    if open_grievances:
        raise ConflictError(
            "The exam cannot be archived while grievances are still open.",
            code="OPEN_GRIEVANCES",
            details={"open_grievances": len(open_grievances)},
        )
    if exam["status"] == lc.RESULTS_DECLARED:
        exam = await transition_exam(
            c,
            exam_id,
            lc.GRIEVANCE_PERIOD,
            now=now,
            allowed_from=[lc.RESULTS_DECLARED],
            actor=user,
            action="exam.grievance_period",
            metadata={"automatic": automatic},
        )
    counts = await _purge_exam_artifacts(c, exam, now)
    archived = await transition_exam(
        c,
        exam_id,
        lc.ARCHIVED,
        now=now,
        allowed_from=[lc.GRIEVANCE_PERIOD],
        fields={
            "archived_at": now,
            "archived_by": user_id(user) if user else None,
            "archive_notes": notes[:2000],
            "artifacts_purged_at": now,
            "archive_counts": counts,
            "archived_automatically": automatic,
        },
        actor=user,
        action="exam.archived",
        metadata={**counts, "automatic": automatic, "notes": notes[:500]},
    )
    if user is not None and canonical_teacher(exam, user):
        await notify(
            c,
            user_id=user_id(user),
            org_id=exam["org_id"],
            notification_type="exam_archived",
            title=f"Exam archived: {exam['title']}",
            body=(
                f"Archived with {counts['deleted_files']} file(s) removed; {counts['retained_results']} result(s) retained."
            ),
            now=now,
            dedupe_key=f"exam_archived:{exam_id}",
            data={"exam_id": exam_id},
        )
    return {
        "exam_id": exam_id,
        "status": archived["status"],
        "deleted_files": counts["deleted_files"],
        "deleted_chunks": counts["deleted_chunks"],
        "deleted_checkpoints": counts["deleted_checkpoints"],
        "retained_results": counts["retained_results"],
        "audit_recorded": True,
    }


def canonical_teacher(exam: dict[str, Any], user: dict[str, Any]) -> bool:
    return bool(user.get("role") == "teacher" or exam.get("created_by") == user_id(user))


async def auto_archive_due_exams(c: Any, now: datetime) -> list[str]:
    """Scheduler hook: archive GRIEVANCE_PERIOD exams past the deadline with no open grievances."""
    archived: list[str] = []
    for exam in await c.exams.list_awaiting_archive(now):
        try:
            await archive_exam(c, exam["id"], now=now, notes="Automatic archive after grievance deadline", automatic=True)
            archived.append(exam["id"])
        except ConflictError as exc:
            logger.info("exam_auto_archive_skipped", exam_id=exam["id"], code=exc.code)
        except Exception as exc:
            logger.warning("exam_auto_archive_failed", exam_id=exam["id"], exc_type=type(exc).__name__)
    return archived


def deadline_window(exam: dict[str, Any]) -> timedelta:
    return exam["deadline_at"] - exam["opens_at"]
