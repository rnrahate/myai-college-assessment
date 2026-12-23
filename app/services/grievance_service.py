"""Grievances: student creation, AI re-score recommendation job, teacher decision, revision & audit.

Nothing changes a mark until a teacher explicitly resolves the grievance. The AI re-score is
stored as `ai_recommendation` only; `apply_grievance_decision` is the single idempotent path
used by both the API and the resumed graph's `finalize_grievance` node.
"""

from __future__ import annotations

import contextlib
from typing import Any

from ai_engine.deps import GraphDeps
from app.core.exceptions import (
    ConflictError,
    DeadlinePassedError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationAppError,
)
from app.core.ids import new_id
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.domain.marks import compute_total, safe_float
from app.schemas.grading import GrievanceCreate, GrievanceOut, GrievanceResolveRequest
from app.services.access import (
    ensure_student_enrolled,
    ensure_teacher_owns_exam,
    get_exam_for_user,
    user_id,
)
from app.services.job_service import dispatch_job, enqueue_job
from app.services.lifecycle_service import notify
from app.services.result_service import sync_result_after_grievance

logger = get_logger(__name__)

_OPEN_STATUSES = {"OPEN", "UNDER_REVIEW", "REOPENED"}


def serialize_grievance(doc: dict[str, Any], *, role: str | None = None) -> GrievanceOut:
    """Hide the internal AI recommendation from students until a teacher has decided."""
    data = dict(doc)
    if role == "student" and str(data.get("status")) in _OPEN_STATUSES:
        data["ai_recommendation"] = None
    return GrievanceOut.model_validate(data)


def _find_score(scores: list[dict[str, Any]], q_no: str) -> dict[str, Any] | None:
    for s in scores:
        if str(s.get("q_no")) == str(q_no):
            return s
    return None


def _rescale_criteria_for_marks(score: dict[str, Any], new_awarded: float) -> list[dict[str, Any]]:
    criteria = [dict(c) for c in (score.get("criteria") or [])]
    q_max = float(score.get("max_marks") or 0.0)
    new_awarded = round(max(0.0, min(q_max, new_awarded)), 4)
    if not criteria:
        return criteria
    old_sum = sum(safe_float(c.get("awarded_marks")) for c in criteria)
    if old_sum > 1e-9:
        factor = new_awarded / old_sum
        running = 0.0
        for idx, crit in enumerate(criteria):
            cmax = float(crit.get("max_marks") or new_awarded)
            if idx == len(criteria) - 1:
                crit["awarded_marks"] = round(max(0.0, min(cmax, new_awarded - running)), 4)
            else:
                val = round(max(0.0, min(cmax, safe_float(crit.get("awarded_marks")) * factor)), 4)
                crit["awarded_marks"] = val
                running += val
        return criteria
    remaining = new_awarded
    for crit in criteria:
        cmax = float(crit.get("max_marks") or 0.0)
        take = round(min(cmax, remaining), 4)
        crit["awarded_marks"] = take
        remaining = round(remaining - take, 4)
    return criteria


# --------------------------------------------------------------------------- student create/list
async def create_grievance(c: Any, payload: GrievanceCreate, student: dict[str, Any]) -> GrievanceOut:
    exam = await get_exam_for_user(c, payload.exam_id, student)
    await ensure_student_enrolled(c, exam, student)
    now = c.clock.now()
    if not lc.results_visible(exam["status"]):
        raise InvalidStateTransitionError(
            "A grievance can only be raised after results are declared.",
            code="RESULTS_NOT_DECLARED",
            details={"status": exam["status"]},
        )
    deadline = exam.get("grievance_deadline_at")
    if exam["status"] == lc.ARCHIVED:
        raise InvalidStateTransitionError("The grievance period for this exam has closed.", code="GRIEVANCE_WINDOW_CLOSED")
    if deadline is not None and now > deadline:
        raise DeadlinePassedError(
            "The grievance window for this exam has closed.",
            code="GRIEVANCE_WINDOW_CLOSED",
            details={"grievance_deadline_at": deadline.isoformat()},
        )
    if exam["status"] not in {lc.RESULTS_DECLARED, lc.GRIEVANCE_PERIOD}:
        raise InvalidStateTransitionError(
            "Grievances are not accepted in the current exam state.",
            code="GRIEVANCE_WINDOW_CLOSED",
            details={"status": exam["status"]},
        )
    evaluation = await c.evaluations.get_by_exam_student(exam["id"], user_id(student))
    if evaluation is None:
        raise NotFoundError("No evaluated submission exists for this exam.", code="EVALUATION_NOT_FOUND")
    q_no = str(payload.q_no)
    score = _find_score(evaluation.get("question_scores") or [], q_no)
    if score is None:
        raise ValidationAppError(f"Question {q_no} is not part of your evaluated paper.", code="QUESTION_NOT_FOUND")
    existing = await c.grievances.list_for_student(student["org_id"], user_id(student))
    duplicate = next(
        (g for g in existing if g.get("exam_id") == exam["id"] and str(g.get("q_no")) == q_no and g.get("status") in _OPEN_STATUSES),
        None,
    )
    if duplicate:
        raise ConflictError(
            "An open grievance already exists for this question.",
            code="DUPLICATE_GRIEVANCE",
            details={"grievance_id": duplicate["id"]},
        )
    grievance = await c.grievances.create(
        {
            "id": new_id("grv"),
            "org_id": exam["org_id"],
            "exam_id": exam["id"],
            "student_id": user_id(student),
            "q_no": q_no,
            "question_id": score.get("question_id"),
            "reason": payload.reason.strip(),
            "status": "OPEN",
            "original_marks": float(score.get("awarded_marks") or 0.0),
            "revised_marks": None,
            "ai_recommendation": None,
            "resolution": None,
            "revisions": [],
            "created_at": now,
            "updated_at": now,
            "resolved_by": None,
            "resolved_at": None,
        }
    )
    await c.audit.log(
        action="grievance.created",
        org_id=exam["org_id"],
        actor_id=user_id(student),
        actor_role="student",
        resource_type="grievance",
        resource_id=grievance["id"],
        exam_id=exam["id"],
        timestamp=now,
        metadata={"q_no": q_no, "original_marks": grievance["original_marks"]},
    )
    job, _created = await enqueue_job(
        c,
        org_id=exam["org_id"],
        exam_id=exam["id"],
        job_type="grievance_rescore",
        ref_id=grievance["id"],
        idempotency_key=f"grievance:{grievance['id']}",
        created_by=user_id(student),
        payload={"grievance_id": grievance["id"], "exam_id": exam["id"], "q_no": q_no},
        now=now,
        workflow_id=f"grievance:{grievance['id']}",
    )
    await c.grievances.col.update_one({"_id": grievance["id"]}, {"$set": {"rescore_job_id": job["id"]}})
    await dispatch_job(c, job)
    fresh = await c.grievances.get(grievance["id"]) or grievance
    return serialize_grievance(fresh, role="student")


async def list_student_grievances(c: Any, student: dict[str, Any]) -> list[GrievanceOut]:
    docs = await c.grievances.list_for_student(student["org_id"], user_id(student))
    return [serialize_grievance(d, role="student") for d in docs]


async def list_exam_grievances(c: Any, exam_id: str, user: dict[str, Any]) -> list[GrievanceOut]:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    docs = await c.grievances.list_for_exam(exam_id)
    return [serialize_grievance(d, role=user.get("role")) for d in docs]


async def get_grievance_for_user(c: Any, grievance_id: str, user: dict[str, Any]) -> GrievanceOut:
    grievance = await c.grievances.get(grievance_id)
    if not grievance or grievance.get("org_id") != user.get("org_id"):
        raise NotFoundError("Grievance not found.", code="GRIEVANCE_NOT_FOUND")
    if user.get("role") == "student":
        if grievance["student_id"] != user_id(user):
            raise NotFoundError("Grievance not found.", code="GRIEVANCE_NOT_FOUND")
    else:
        exam = await c.exams.get(grievance["exam_id"])
        if not exam:
            raise NotFoundError("Exam for this grievance was not found.", code="EXAM_NOT_FOUND")
        await ensure_teacher_owns_exam(c, exam, user)
    return serialize_grievance(grievance, role=user.get("role"))


# --------------------------------------------------------------------------- decision application
async def apply_grievance_decision(
    c: Any,
    grievance_id: str,
    *,
    decision: str,
    revised_marks: float | None,
    justification: str,
    resolved_by: str,
    resolved_at: Any = None,
    already_applied: bool = False,
) -> dict[str, Any]:
    """Idempotently apply a teacher decision to a grievance (mark revision + audit + result sync)."""
    norm = str(decision or "").upper()
    if norm not in {"UPHELD", "REJECTED"}:
        raise ValidationAppError("Decision must be UPHELD or REJECTED.", code="INVALID_GRIEVANCE_DECISION")
    grievance = await c.grievances.get(grievance_id)
    if not grievance:
        raise NotFoundError("Grievance not found.", code="GRIEVANCE_NOT_FOUND")
    if grievance.get("status") in {"UPHELD", "REJECTED"}:
        if grievance["status"] != norm and not already_applied:
            raise ConflictError(
                "Grievance was already resolved with a different decision.",
                code="GRIEVANCE_ALREADY_RESOLVED",
                details={"status": grievance["status"]},
            )
        return {**grievance, "decision": grievance["status"]}
    exam = await c.exams.get(grievance["exam_id"])
    evaluation = await c.evaluations.get_by_exam_student(grievance["exam_id"], grievance["student_id"])
    if not exam or not evaluation:
        raise NotFoundError("Exam or evaluation for this grievance was not found.", code="GRIEVANCE_CONTEXT_MISSING")
    now = resolved_at or c.clock.now()
    if isinstance(now, str):
        from datetime import datetime as _dt

        now = _dt.fromisoformat(now.replace("Z", "+00:00"))
    q_no = str(grievance["q_no"])
    scores = [dict(s) for s in (evaluation.get("question_scores") or [])]
    target = _find_score(scores, q_no)
    if target is None:
        raise ValidationAppError(f"Question {q_no} has no score on the evaluation.", code="QUESTION_SCORE_NOT_FOUND")
    previous_marks = float(target.get("awarded_marks") or 0.0)
    q_max = float(target.get("max_marks") or 0.0)
    old_total = float(evaluation.get("total_marks") or 0.0)
    old_percentage = float(evaluation.get("percentage") or 0.0)
    rec = grievance.get("ai_recommendation") or {}

    updated_evaluation: dict[str, Any] | None = None
    applied_marks: float | None = None
    if norm == "UPHELD":
        candidate = revised_marks if revised_marks is not None else rec.get("proposed_marks")
        if candidate is None:
            raise ValidationAppError(
                "revised_marks is required when upholding a grievance without an AI recommendation.",
                code="REVISED_MARKS_REQUIRED",
            )
        applied_marks = round(float(candidate), 4)
        if applied_marks < 0 or applied_marks > q_max + 1e-6:
            raise ValidationAppError(
                f"Revised marks must be between 0 and {q_max}.",
                code="MARKS_OUT_OF_RANGE",
                details={"max_marks": q_max},
            )
        applied_marks = max(0.0, min(q_max, applied_marks))
        original_flags = list(target.get("flags") or [])
        target["criteria"] = _rescale_criteria_for_marks(target, applied_marks)
        target["awarded_marks"] = applied_marks
        target["status"] = "REVIEWED"
        target["flags"] = []
        target["resolved_flags"] = sorted(set(target.get("resolved_flags") or []) | set(original_flags))
        target["grievance_adjustment"] = {
            "grievance_id": grievance_id,
            "previous_marks": previous_marks,
            "new_marks": applied_marks,
            "resolved_by": resolved_by,
            "resolved_at": now.isoformat() if hasattr(now, "isoformat") else str(now),
        }
        target["reviewed_by"] = resolved_by
        target["reviewed_at"] = now
        target["review_note"] = justification[:500]
        questions_version = int(evaluation.get("questions_version") or exam.get("questions_version") or 0)
        question_docs = await c.questions.list_version(exam["id"], questions_version) if questions_version else []
        if not question_docs:
            question_docs = [
                {
                    "q_no": s.get("q_no"),
                    "max_marks": s.get("max_marks"),
                    "optional": s.get("optional", False),
                    "optional_group": s.get("optional_group"),
                }
                for s in scores
            ]
        policy = exam.get("policy") or {}
        total = compute_total(scores, question_docs, rounding_policy=str(policy.get("rounding") or "nearest_0.5"))
        max_marks = float(exam.get("max_marks") or evaluation.get("max_marks") or 0.0)
        percentage = round((total / max_marks) * 100.0, 2) if max_marks > 0 else 0.0
        remaining_flags: list[str] = []
        for s in scores:
            remaining_flags.extend(str(f) for f in (s.get("flags") or []))
        still_needs_review = any(s.get("status") == "NEEDS_REVIEW" for s in scores)
        fields = {
            "question_scores": scores,
            "total_marks": total,
            "max_marks": max_marks,
            "percentage": percentage,
            "flags": sorted(set(remaining_flags)),
            "status": "NEEDS_REVIEW" if still_needs_review else "REVIEWED",
            "reviewed_by": resolved_by,
            "reviewed_at": now,
        }
        revision_no = int(evaluation.get("revision") or 1) + 1
        revision_entry = {
            "revision": revision_no,
            "type": "grievance",
            "grievance_id": grievance_id,
            "q_no": q_no,
            "previous_marks": previous_marks,
            "new_marks": applied_marks,
            "justification": justification[:1000],
            "resolved_by": resolved_by,
            "resolved_at": now.isoformat() if hasattr(now, "isoformat") else str(now),
            "total_marks_before": old_total,
            "total_marks_after": total,
        }
        updated_evaluation = await c.evaluations.apply_revision(evaluation["id"], revision_entry, fields, now)
        if updated_evaluation is None:
            raise ConflictError("Evaluation revision could not be applied.", code="EVALUATION_UPDATE_FAILED")
    else:
        applied_marks = previous_marks

    new_total = float((updated_evaluation or evaluation).get("total_marks") or 0.0)
    new_percentage = float((updated_evaluation or evaluation).get("percentage") or 0.0)
    resolution = {
        "decision": norm,
        "revised_marks": applied_marks,
        "previous_marks": previous_marks,
        "justification": justification.strip()[:3000],
        "resolved_by": resolved_by,
        "resolved_at": now,
        "evaluation_id": evaluation["id"],
        "evaluation_revision": int((updated_evaluation or evaluation).get("revision") or 1),
        "total_marks_before": old_total,
        "total_marks_after": new_total,
        "percentage_before": old_percentage,
        "percentage_after": new_percentage,
        "ai_proposed_marks": rec.get("proposed_marks"),
        "ai_recommendation_status": ("accepted" if norm == "UPHELD" and applied_marks == rec.get("proposed_marks") else "modified") if norm == "UPHELD" else "rejected",
    }
    revision_no_g = len(grievance.get("revisions") or []) + 1
    grievance_revision = {
        "revision": revision_no_g,
        "decision": norm,
        "revised_marks": applied_marks,
        "previous_marks": previous_marks,
        "justification": justification.strip()[:1000],
        "resolved_by": resolved_by,
        "resolved_at": now.isoformat() if hasattr(now, "isoformat") else str(now),
    }
    resolved = await c.grievances.resolve(
        grievance_id,
        fields={
            "status": norm,
            "revised_marks": applied_marks,
            "resolution": resolution,
            "resolved_by": resolved_by,
            "resolved_at": now,
            "decision": norm,
        },
        revision=grievance_revision,
        allowed_from=["OPEN", "UNDER_REVIEW", "REOPENED"],
        now=now,
    )
    if resolved is None:
        fresh = await c.grievances.get(grievance_id)
        if fresh and fresh.get("status") in {"UPHELD", "REJECTED"}:
            return {**fresh, "decision": fresh["status"]}
        raise ConflictError("Grievance was modified concurrently; please retry.", code="GRIEVANCE_CONFLICT")

    if updated_evaluation is not None:
        await sync_result_after_grievance(c, exam, updated_evaluation, now)
    await c.audit.log(
        action="grievance.resolved",
        org_id=exam["org_id"],
        actor_id=resolved_by,
        actor_role="teacher",
        resource_type="grievance",
        resource_id=grievance_id,
        exam_id=exam["id"],
        timestamp=now,
        metadata={
            "student_id": grievance["student_id"],
            "q_no": q_no,
            "decision": norm,
            "previous_marks": previous_marks,
            "revised_marks": applied_marks,
            "total_marks_before": old_total,
            "total_marks_after": new_total,
            "justification": justification[:500],
            "evaluation_id": evaluation["id"],
        },
    )
    await notify(
        c,
        user_id=grievance["student_id"],
        org_id=exam["org_id"],
        notification_type="grievance_resolved",
        title=f"Grievance {'upheld' if norm == 'UPHELD' else 'rejected'}: {exam['title']}",
        body=(
            f"Your grievance for question {q_no} was {norm}. "
            + (
                f"Marks changed from {previous_marks} to {applied_marks}; your revised total is {new_total}."
                if norm == "UPHELD"
                else "The original marks were retained."
            )
        ),
        now=now,
        dedupe_key=f"grievance_resolved:{grievance_id}",
        data={"grievance_id": grievance_id, "exam_id": exam["id"], "decision": norm},
    )
    return {**resolved, "decision": norm}


# --------------------------------------------------------------------------- teacher API resolve
async def resolve_grievance_via_api(c: Any, grievance_id: str, payload: GrievanceResolveRequest, user: dict[str, Any]) -> GrievanceOut:
    grievance = await c.grievances.get(grievance_id)
    if not grievance or grievance.get("org_id") != user.get("org_id"):
        raise NotFoundError("Grievance not found.", code="GRIEVANCE_NOT_FOUND")
    exam = await c.exams.get(grievance["exam_id"])
    if not exam:
        raise NotFoundError("Exam for this grievance was not found.", code="EXAM_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    if grievance.get("status") in {"UPHELD", "REJECTED"}:
        raise ConflictError(
            "Grievance has already been resolved.",
            code="GRIEVANCE_ALREADY_RESOLVED",
            details={"status": grievance["status"]},
        )
    if grievance.get("status") not in _OPEN_STATUSES:
        raise ConflictError("Grievance is not open for resolution.", code="GRIEVANCE_NOT_OPEN")
    if payload.decision == "UPHELD" and payload.revised_marks is None:
        rec = grievance.get("ai_recommendation") or {}
        if rec.get("proposed_marks") is None:
            raise ValidationAppError(
                "revised_marks is required (no AI recommendation is available yet).",
                code="REVISED_MARKS_REQUIRED",
            )
    now = c.clock.now()
    applied = await apply_grievance_decision(
        c,
        grievance_id,
        decision=payload.decision,
        revised_marks=payload.revised_marks,
        justification=payload.justification,
        resolved_by=user_id(user),
        resolved_at=now,
    )
    await _resume_grievance_graph(c, grievance, payload, user, now, revision=applied.get("revision") or len(applied.get("revisions") or []))
    fresh = await c.grievances.get(grievance_id) or applied
    return serialize_grievance(fresh, role=user.get("role"))


async def _resume_grievance_graph(c: Any, grievance: dict[str, Any], payload: GrievanceResolveRequest, user: dict[str, Any], now: Any, *, revision: int) -> None:
    thread_id = f"grievance:{grievance['id']}"
    job_id = grievance.get("rescore_job_id")
    resume_payload = {
        "decision": payload.decision,
        "revised_marks": grievance.get("revised_marks"),
        "justification": payload.justification,
        "resolved_by": user_id(user),
        "resolved_at": now.isoformat(),
        "already_applied": True,
    }
    fresh = await c.grievances.get(grievance["id"]) or {}
    if fresh.get("revised_marks") is not None:
        resume_payload["revised_marks"] = fresh.get("revised_marks")
    deps = GraphDeps(container=c, job_id=job_id, workflow_id=thread_id, exam_id=grievance["exam_id"], org_id=grievance.get("org_id"))
    try:
        await c.runner.run("master", {}, thread_id=thread_id, deps=deps, resume=resume_payload)
    except Exception as exc:  # decision is already durable; checkpoint resume is best-effort
        logger.warning(
            "grievance_graph_resume_failed",
            grievance_id=grievance["id"],
            exc_type=type(exc).__name__,
            revision=revision,
        )
        with contextlib.suppress(Exception):
            await c.grievances.col.update_one(
                {"_id": grievance["id"]}, {"$set": {"graph_resume_pending": True, "updated_at": now}}
            )


__all__ = [
    "apply_grievance_decision",
    "create_grievance",
    "get_grievance_for_user",
    "list_exam_grievances",
    "list_student_grievances",
    "resolve_grievance_via_api",
    "serialize_grievance",
]
