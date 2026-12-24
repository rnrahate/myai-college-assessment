"""Durable job execution: lease claim, workflow dispatch, retry classification, completion.

Workers call `execute_job(container, job_id, worker_id)`. Claiming is atomic via
`JobRepository.claim` (PENDING/RETRY due, or a stale RUNNING lease). The handler runs the
master graph with a deterministic thread id, so a retried job resumes from the latest
checkpoint instead of repeating completed model calls. All failure paths update the job
record, emit sanitized progress events and keep evaluation-run status consistent.
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import FaultInjector, GraphDeps
from ai_engine.state.assessment_state import new_state
from ai_engine.streaming import events as ev
from app.core.exceptions import AppError, NotFoundError, ValidationAppError
from app.core.logging import get_logger, job_id_var, workflow_id_var
from app.repositories.jobs import JOB_DEAD_LETTER, JOB_FAILED, JOB_RETRY
from app.services.job_service import emit_job_event
from infrastructure.observability.metrics import METRICS
from infrastructure.observability.tracing import get_observability

logger = get_logger(__name__)


async def _recover_failed_preparation(c: Any, job: dict[str, Any], error: dict[str, Any], now: Any) -> bool:
    """Return a terminally failed preparation to DRAFT and notify the teacher.

    Without this the exam would sit in PREPARING forever (uploads locked, no
    Start button, hidden from students). Fail-soft: never masks the original
    job error; returns True when the rollback happened.
    """
    exam_id = job.get("exam_id") or ""
    if not exam_id:
        return False
    try:
        from app.domain import lifecycle as lc
        from app.services.lifecycle_service import notify, transition_exam

        exam = await c.exams.get(exam_id)
        if not exam or exam.get("status") != lc.PREPARING:
            return False
        await transition_exam(
            c,
            exam_id,
            lc.DRAFT,
            now=now,
            allowed_from=[lc.PREPARING],
            action="exam.preparation_failed",
            metadata={"job_id": job.get("id"), "error_code": (error or {}).get("code")},
        )
        await notify(
            c,
            user_id=str(exam.get("created_by") or ""),
            org_id=exam.get("org_id"),
            notification_type="preparation_failed",
            title="Teacher preparation failed - exam returned to draft",
            body=(
                (error or {}).get("message")
                or "Question paper preparation failed."
            ),
            now=now,
            dedupe_key=f"prep_failed:{job.get('id')}:{(error or {}).get('code') or 'ERR'}",
            data={"exam_id": exam_id, "job_id": job.get("id"), "error_code": (error or {}).get("code")},
        )
        logger.warning("preparation_rolled_back_to_draft", exam_id=exam_id, job_id=job.get("id"), code=(error or {}).get("code"))
        return True
    except Exception:  # recovery must never mask the job error
        logger.warning("preparation_recovery_failed", exam_id=exam_id, exc_info=True)
        return False


def _deps_for_job(c: Any, job: dict[str, Any]) -> GraphDeps:
    faults = getattr(c, "faults", None)
    if faults is None:
        faults = FaultInjector()
    return GraphDeps(
        container=c,
        job_id=job.get("id"),
        workflow_id=job.get("workflow_id") or job.get("id"),
        exam_id=job.get("exam_id"),
        org_id=job.get("org_id"),
        faults=faults,
    )


# --------------------------------------------------------------------------- handlers
async def _handle_teacher_preparation(c: Any, job: dict[str, Any], deps: GraphDeps, now: Any) -> dict[str, Any]:
    exam = await c.exams.get(job.get("exam_id") or "")
    if not exam:
        raise NotFoundError("Exam for teacher preparation job was not found.", code="EXAM_NOT_FOUND")
    thread_id = f"teacher:{exam['id']}"
    state = new_state(
        entry_mode="teacher_preparation",
        workflow_id=job.get("workflow_id") or job["id"],
        thread_id=thread_id,
        job_id=job["id"],
        org_id=exam["org_id"],
        exam_id=exam["id"],
        subject_id=exam.get("subject_id"),
        question_paper_document_id=exam.get("question_paper_document_id") or "",
        answer_key_document_id=exam.get("answer_key_document_id") or "",
        document_id=exam.get("question_paper_document_id") or "",
        document_kind="question_paper",
        ocr_pending_pages=[],
        pages_done={},
        extraction_artifact_id="",
        needs_review_reasons=[],
    )
    result = await c.runner.run("master", state, thread_id=thread_id, deps=deps)
    summary = result.summary()
    if result.interrupted:
        payload = result.interrupt if isinstance(result.interrupt, dict) else {}
        rubric_id = result.values.get("rubric_proposed_id") or payload.get("rubric_id") or exam.get("pending_rubric_id")
        summary["status"] = "awaiting_approval"
        summary["interrupted"] = True
        summary["interrupt"] = payload
        summary["rubric_id"] = rubric_id
        summary["exam_id"] = exam["id"]
        await emit_job_event(
            c,
            job,
            stage=ev.STAGE_RUBRIC,
            status=ev.STATUS_AWAITING_APPROVAL,
            message="Teacher preparation finished; rubric proposal is awaiting teacher approval.",
            now=c.clock.now(),
            rubric_id=rubric_id,
        )
    else:
        fresh_exam = await c.exams.get(exam["id"]) or {}
        summary["exam_id"] = exam["id"]
        summary["exam_status"] = fresh_exam.get("status")
        summary["rubric_id"] = result.values.get("rubric_proposed_id") or fresh_exam.get("active_rubric_id")
    return summary


async def _handle_evaluate_submission(c: Any, job: dict[str, Any], deps: GraphDeps, now: Any) -> dict[str, Any]:
    payload = job.get("payload") or {}
    exam_id = job.get("exam_id") or payload.get("exam_id")
    exam = await c.exams.get(exam_id or "")
    if not exam:
        raise NotFoundError("Exam for evaluation job was not found.", code="EXAM_NOT_FOUND")
    run_id = payload.get("evaluation_run_id") or job.get("ref_id") or ""
    run = await c.runs.get(run_id)
    if not run:
        raise NotFoundError("Evaluation run was not found.", code="EVALUATION_RUN_NOT_FOUND")
    evaluation_id = payload.get("evaluation_id") or ""
    evaluation = await c.evaluations.get(evaluation_id) if evaluation_id else None
    if evaluation is None:
        evaluation = await c.evaluations.get_by_run(run["id"])
    if evaluation is None:
        raise NotFoundError("Evaluation record was not found for the run.", code="EVALUATION_NOT_FOUND")
    submission_id = payload.get("submission_id") or run.get("submission_id") or ""
    submission = await c.submissions.get(submission_id)
    if not submission:
        raise NotFoundError("Submission for evaluation job was not found.", code="SUBMISSION_NOT_FOUND")
    document_id = payload.get("document_id") or submission.get("current_document_id")
    if not document_id:
        raise ValidationAppError("The frozen submission has no valid uploaded document.", code="SUBMISSION_DOCUMENT_MISSING")

    if (
        run.get("status") in {"COMPLETED", "NEEDS_REVIEW"}
        and evaluation.get("status") in {"AUTO_GRADED", "NEEDS_REVIEW", "REVIEWED"}
        and evaluation.get("feedback_completed_at")
    ):
        return {
            "status": evaluation.get("status"),
            "evaluation_status": evaluation.get("status"),
            "evaluation_id": evaluation["id"],
            "evaluation_run_id": run["id"],
            "total_marks": evaluation.get("total_marks"),
            "interrupted": False,
            "already_completed": True,
            "exam_id": exam["id"],
        }

    if run.get("status") == "PENDING":
        await c.runs.update_status(run["id"], "RUNNING", now, started_at=now)
    policy = exam.get("policy") or {}
    thread_id = f"eval:{run['id']}"
    state = new_state(
        entry_mode="student_processing",
        workflow_id=job.get("workflow_id") or job["id"],
        thread_id=thread_id,
        job_id=job["id"],
        org_id=exam["org_id"],
        exam_id=exam["id"],
        subject_id=exam.get("subject_id"),
        student_id=submission["student_id"],
        submission_id=submission["id"],
        evaluation_run_id=run["id"],
        evaluation_id=evaluation["id"],
        document_id=document_id,
        document_kind="submission",
        rubric_id=run.get("rubric_id") or exam.get("active_rubric_id"),
        rubric_version=int(run.get("rubric_version") or exam.get("rubric_version") or 0),
        questions_version=int(run.get("questions_version") or exam.get("questions_version") or 0),
        knowledge_version=int(run.get("knowledge_version") or exam.get("knowledge_version") or 0),
        exam_max_marks=float(exam.get("max_marks") or 0.0),
        rounding_policy=str(policy.get("rounding") or "nearest_0.5"),
        tavily_enabled=bool(exam.get("tavily_enabled")),
        ocr_pending_pages=[],
        pages_done={},
        extraction_artifact_id="",
        needs_review_reasons=[],
        question_index=0,
        question_scores={},
        question_attempts={},
        grading_mode=c.settings.ai_mode,
    )
    result = await c.runner.run("master", state, thread_id=thread_id, deps=deps)
    summary = result.summary()
    evaluation_after = await c.evaluations.get(evaluation["id"]) or {}
    run_after = await c.runs.get(run["id"]) or {}
    final_eval_status = evaluation_after.get("status") or summary.get("evaluation_status")
    summary.update(
        {
            "status": final_eval_status,
            "evaluation_status": final_eval_status,
            "run_status": run_after.get("status"),
            "evaluation_id": evaluation["id"],
            "evaluation_run_id": run["id"],
            "exam_id": exam["id"],
            "total_marks": evaluation_after.get("total_marks"),
            "max_marks": evaluation_after.get("max_marks"),
            "percentage": evaluation_after.get("percentage"),
            "feedback_done": bool(evaluation_after.get("feedback_completed_at")),
            "interrupted": False,
        }
    )
    # Safety net: finalize_evaluation calls this before feedback exists, so re-check now.
    try:
        from app.services.lifecycle_service import maybe_mark_review_pending

        await maybe_mark_review_pending(c, exam["id"], c.clock.now())
    except Exception as exc:
        logger.warning("review_pending_check_failed", exam_id=exam["id"], exc_type=type(exc).__name__)
    return summary


async def _handle_grievance_rescore(c: Any, job: dict[str, Any], deps: GraphDeps, now: Any) -> dict[str, Any]:
    payload = job.get("payload") or {}
    grievance_id = payload.get("grievance_id") or job.get("ref_id") or ""
    grievance = await c.grievances.get(grievance_id)
    if not grievance:
        raise NotFoundError("Grievance for re-score job was not found.", code="GRIEVANCE_NOT_FOUND")
    if grievance.get("status") not in {"OPEN", "UNDER_REVIEW", "REOPENED"}:
        return {
            "status": "already_resolved",
            "grievance_id": grievance_id,
            "grievance_status": grievance.get("status"),
            "interrupted": False,
        }
    exam = await c.exams.get(grievance["exam_id"])
    if not exam:
        raise NotFoundError("Exam for grievance re-score was not found.", code="EXAM_NOT_FOUND")
    thread_id = f"grievance:{grievance_id}"
    state = new_state(
        entry_mode="grievance",
        workflow_id=job.get("workflow_id") or job["id"],
        thread_id=thread_id,
        job_id=job["id"],
        org_id=exam["org_id"],
        exam_id=exam["id"],
        subject_id=exam.get("subject_id"),
        grievance_id=grievance_id,
        student_id=grievance["student_id"],
        disputed_q_no=str(grievance["q_no"]),
    )
    result = await c.runner.run("master", state, thread_id=thread_id, deps=deps)
    summary = result.summary()
    fresh = await c.grievances.get(grievance_id) or {}
    summary["grievance_id"] = grievance_id
    summary["grievance_status"] = fresh.get("status")
    summary["exam_id"] = exam["id"]
    if result.interrupted:
        summary["status"] = "awaiting_review"
        summary["interrupted"] = True
        summary["interrupt"] = result.interrupt if isinstance(result.interrupt, dict) else {}
        await emit_job_event(
            c,
            job,
            stage=ev.STAGE_GRIEVANCE,
            status=ev.STATUS_AWAITING_REVIEW,
            message="Independent re-score prepared; awaiting teacher decision.",
            now=c.clock.now(),
            grievance_id=grievance_id,
            q_no=str(grievance.get("q_no")),
        )
    else:
        summary["status"] = fresh.get("status") or summary.get("status")
        summary["interrupted"] = False
    return summary


_HANDLERS = {
    "teacher_preparation": _handle_teacher_preparation,
    "evaluate_submission": _handle_evaluate_submission,
    "grievance_rescore": _handle_grievance_rescore,
}


# --------------------------------------------------------------------------- failure sync
async def _sync_run_status_after_failure(c: Any, job: dict[str, Any], new_job_status: str, now: Any, error: dict[str, Any]) -> None:
    if job.get("type") != "evaluate_submission":
        return
    payload = job.get("payload") or {}
    run_id = payload.get("evaluation_run_id") or job.get("ref_id")
    if not run_id:
        return
    try:
        run = await c.runs.get(run_id)
        if not run or run.get("status") in {"COMPLETED", "NEEDS_REVIEW"}:
            return
        if new_job_status == JOB_RETRY:
            await c.runs.update_status(run_id, "PENDING", now, last_error=error)
        elif new_job_status == JOB_DEAD_LETTER:
            await c.runs.update_status(run_id, "FAILED", now, last_error=error)
        else:
            await c.runs.update_status(run_id, "FAILED", now, last_error=error)
    except Exception as exc:  # status sync must never mask the original failure
        logger.warning("run_status_sync_failed", run_id=run_id, exc_type=type(exc).__name__)


# --------------------------------------------------------------------------- execution
async def execute_job(container: Any, job_id: str, *, worker_id: str = "worker") -> dict[str, Any]:
    """Claim and execute one durable job. Returns a small status dict; never raises."""
    c = container
    claim_time = c.clock.now()
    job = await c.jobs.claim(
        job_id,
        worker_id=worker_id,
        lease_seconds=int(c.settings.job_lease_seconds),
        now=claim_time,
    )
    if job is None:
        return {"claimed": False, "job_id": job_id}
    token = job["lease_token"]
    job_tok = job_id_var.set(job_id)
    wf_tok = workflow_id_var.set(job.get("workflow_id") or job_id)
    await emit_job_event(
        c,
        job,
        stage=ev.STAGE_JOB,
        status=ev.STATUS_STARTED,
        message=f"Job '{job.get('type')}' started (attempt {job.get('attempts')} of {job.get('max_attempts')}).",
        now=claim_time,
        attempt=job.get("attempts"),
        max_attempts=job.get("max_attempts"),
        job_type=job.get("type"),
    )
    obs = get_observability(c)
    if obs is not None:
        obs.trace_event(
            "job.started",
            metadata={
                "job_id": job_id,
                "job_type": job.get("type"),
                "workflow_id": job.get("workflow_id"),
                "exam_id": job.get("exam_id"),
                "org_id": job.get("org_id"),
                "attempt": job.get("attempts"),
                "max_attempts": job.get("max_attempts"),
            },
        )
    METRICS.inc("jobs_claimed")
    try:
        handler = _HANDLERS.get(job.get("type") or "")
        if handler is None:
            raise AppError(f"Unsupported job type '{job.get('type')}'.", code="UNSUPPORTED_JOB_TYPE")
        deps = _deps_for_job(c, job)
        if obs is not None:
            with obs.span(
                "job.execute",
                metadata={"job_id": job_id, "job_type": job.get("type"), "exam_id": job.get("exam_id")},
            ):
                summary = await handler(c, job, deps, claim_time)
        else:
            summary = await handler(c, job, deps, claim_time)
        done_time = c.clock.now()
        completed = await c.jobs.complete(job_id, token, now=done_time, summary=summary)
        if not completed:
            logger.warning("job_lease_lost_before_completion", job_id=job_id)
            return {"claimed": True, "job_id": job_id, "stale": True}
        summary_status = str(summary.get("status") or "")
        if summary_status == "awaiting_approval":
            final_event = "awaiting_approval"
        elif summary_status == "awaiting_review":
            final_event = "awaiting_review"
        else:
            needs_review = summary_status == "NEEDS_REVIEW" or summary.get("evaluation_status") == "NEEDS_REVIEW"
            if summary.get("already_resolved"):
                final_event = "completed"
            else:
                final_event = "completed_with_warnings" if needs_review else "completed"
        if final_event == "awaiting_approval":
            await emit_job_event(
                c, job, stage=ev.STAGE_JOB, status=ev.STATUS_AWAITING_APPROVAL,
                message="Workflow paused awaiting teacher approval.", now=done_time, terminal=False,
                rubric_id=summary.get("rubric_id"),
            )
        elif final_event == "awaiting_review":
            await emit_job_event(
                c, job, stage=ev.STAGE_JOB, status=ev.STATUS_AWAITING_REVIEW,
                message="Workflow paused awaiting teacher decision.", now=done_time, terminal=False,
                grievance_id=summary.get("grievance_id"),
            )
        else:
            await emit_job_event(
                c,
                job,
                stage=ev.STAGE_JOB,
                status=ev.STATUS_COMPLETED_WITH_WARNINGS if final_event == "completed_with_warnings" else ev.STATUS_COMPLETED,
                message=(
                    "Job completed with items flagged for teacher review."
                    if final_event == "completed_with_warnings"
                    else "Job completed successfully."
                ),
                now=done_time,
                terminal=True,
                job_type=job.get("type"),
                evaluation_id=summary.get("evaluation_id"),
                run_id=summary.get("evaluation_run_id"),
                result_status=summary.get("evaluation_status") or summary.get("status"),
            )
        if obs is not None:
            obs.trace_event(
                "job.completed",
                metadata={
                    "job_id": job_id,
                    "job_type": job.get("type"),
                    "exam_id": job.get("exam_id"),
                    "summary_status": summary_status,
                    "final_event": final_event,
                },
            )
        METRICS.inc("jobs_completed")
        return {"claimed": True, "job_id": job_id, "status": "COMPLETED", "summary_status": summary_status}
    except Exception as exc:
        error_time = c.clock.now()
        if isinstance(exc, AppError):
            retryable = bool(getattr(exc, "retryable", False))
            code = exc.code
            message = exc.message[:300]
        else:
            # Unexpected infrastructure errors are retried up to the bounded attempt limit.
            retryable = True
            code = "UNEXPECTED_ERROR"
            message = type(exc).__name__
        error = {"type": type(exc).__name__, "code": code, "message": message, "retryable": retryable}
        logger.warning("job_execution_failed", job_id=job_id, job_type=job.get("type"), code=code, retryable=retryable)
        if obs is not None:
            obs.trace_event(
                "job.failed",
                metadata={
                    "job_id": job_id,
                    "job_type": job.get("type"),
                    "exam_id": job.get("exam_id"),
                    "error_type": type(exc).__name__,
                    "error_code": code,
                    "retryable": retryable,
                    "attempt": job.get("attempts"),
                },
            )
        METRICS.inc("jobs_failed")
        failed = await c.jobs.fail(
            job_id,
            token,
            error=error,
            retryable=retryable,
            now=error_time,
            base_delay_seconds=int(c.settings.job_retry_base_seconds),
        )
        if failed is None:
            logger.warning("job_lease_lost_before_failure_recorded", job_id=job_id)
            return {"claimed": True, "job_id": job_id, "stale": True}
        new_status = failed["status"]
        await _sync_run_status_after_failure(c, job, new_status, error_time, error)
        recovered = False
        if new_status in {JOB_FAILED, JOB_DEAD_LETTER} and job.get("type") == "teacher_preparation":
            recovered = await _recover_failed_preparation(c, job, error, error_time)
        recovery_note = (
            " Exam returned to DRAFT - fix the document and start preparation again."
            if recovered
            else ""
        )
        if new_status == JOB_RETRY:
            await emit_job_event(
                c,
                failed,
                stage=ev.STAGE_JOB,
                status=ev.STATUS_RETRY,
                message=f"Transient failure ({code}); retry scheduled.",
                now=error_time,
                retryable=True,
                attempt=failed.get("attempts"),
                max_attempts=failed.get("max_attempts"),
                error_code=code,
                job_type=failed.get("type"),
            )
        elif new_status == JOB_DEAD_LETTER:
            await emit_job_event(
                c,
                failed,
                stage=ev.STAGE_JOB,
                status=ev.STATUS_DEAD_LETTER,
                message=f"Job exhausted its retry budget ({code}).{recovery_note}",
                now=error_time,
                retryable=False,
                attempt=failed.get("attempts"),
                max_attempts=failed.get("max_attempts"),
                error_code=code,
                terminal=True,
                job_type=failed.get("type"),
            )
        else:
            await emit_job_event(
                c,
                failed,
                stage=ev.STAGE_JOB,
                status=ev.STATUS_FAILED,
                message=f"Job failed ({code}).{recovery_note}",
                now=error_time,
                retryable=False,
                attempt=failed.get("attempts"),
                max_attempts=failed.get("max_attempts"),
                error_code=code,
                terminal=True,
                job_type=failed.get("type"),
            )
        return {"claimed": True, "job_id": job_id, "status": new_status, "error_code": code}
    finally:
        job_id_var.reset(job_tok)
        workflow_id_var.reset(wf_tok)
