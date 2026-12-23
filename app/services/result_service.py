"""Results: explicit declaration, per-student visibility, manual mark revision, dashboards."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import (
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    PermissionDeniedError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.domain.marks import compute_total, safe_float
from app.schemas.grading import (
    DeclareResultsRequest,
    DeclareResultsResponse,
    EvaluationOut,
    ManualMarksResponse,
    MarksPatch,
    MyResultResponse,
    ResultOut,
    StudentDashboardOut,
    TeacherDashboardOut,
)
from app.schemas.submission import EvaluationStatusOut, SubmissionOut
from app.services.access import (
    class_ids_for_user,
    ensure_student_enrolled,
    ensure_teacher_owns_exam,
    get_exam_for_user,
    user_id,
)
from app.services.lifecycle_service import notify, transition_exam

logger = get_logger(__name__)

_STATUS_LABELS = {
    "ABSENT": "Absent",
    "NEEDS_REVIEW": "Needs review",
    "REVIEWED": "Reviewed",
    "FAILED": "Failed",
}


def _student_question_scores(question_scores: list[dict[str, Any]], *, include_answers: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for qs in question_scores or []:
        item = {
            "q_no": qs.get("q_no"),
            "question_id": qs.get("question_id"),
            "max_marks": qs.get("max_marks"),
            "awarded_marks": qs.get("awarded_marks"),
            "criteria": qs.get("criteria") or [],
            "status": qs.get("status", "AUTO"),
            "feedback": qs.get("feedback", ""),
            "flags": qs.get("flags") or [],
            "verification": qs.get("verification"),
            "scoring_method": qs.get("scoring_method", ""),
            "student_answer_preview": (qs.get("student_answer_preview") or "") if include_answers else "",
            "source_refs": qs.get("source_refs") or [],
        }
        out.append(item)
    return out


def _answer_key_lookup(question_scores: list[dict[str, Any]], q_no: str) -> dict[str, Any]:
    for qs in question_scores:
        if str(qs.get("q_no")) == str(q_no):
            return qs
    raise ValidationAppError(f"Question {q_no} has no evaluation score.", code="QUESTION_SCORE_NOT_FOUND")


def _recompute_evaluation_fields(evaluation: dict[str, Any], scores: list[dict[str, Any]], questions: list[dict[str, Any]], exam: dict[str, Any]) -> dict[str, Any]:
    policy = exam.get("policy") or {}
    rounding = str(policy.get("rounding") or "nearest_0.5")
    total = compute_total(scores, questions, rounding_policy=rounding)
    max_marks = float(exam.get("max_marks") or evaluation.get("max_marks") or 0.0)
    percentage = round((total / max_marks) * 100.0, 2) if max_marks > 0 else 0.0
    flags: list[str] = []
    for s in scores:
        flags.extend(str(f) for f in (s.get("flags") or []))
    still_needs_review = any(s.get("status") == "NEEDS_REVIEW" for s in scores)
    evaluation_flags = sorted(set(flags))
    return {
        "total_marks": total,
        "max_marks": max_marks,
        "percentage": percentage,
        "question_scores": scores,
        "flags": evaluation_flags,
        "status": "NEEDS_REVIEW" if still_needs_review else "REVIEWED",
    }


def _rescale_manual_criteria(score: dict[str, Any], new_awarded: float, criterion_marks: dict[str, float] | None) -> list[dict[str, Any]]:
    criteria = [dict(item) for item in (score.get("criteria") or [])]
    q_max = float(score.get("max_marks") or 0.0)
    if new_awarded < 0 or new_awarded > q_max + 1e-6:
        raise ValidationAppError(
            f"Awarded marks must be between 0 and {q_max}.",
            code="MARKS_OUT_OF_RANGE",
            details={"max_marks": q_max},
        )
    if criterion_marks:
        by_id = {str(c.get("criterion_id")): c for c in criteria}
        unknown = [cid for cid in criterion_marks if cid not in by_id]
        if unknown:
            raise ValidationAppError(
                "Unknown criterion id(s) in criterion_marks.",
                code="CRITERION_NOT_FOUND",
                details={"criteria": unknown[:5]},
            )
        for cid, val in criterion_marks.items():
            crit = by_id[cid]
            cmax = float(crit.get("max_marks") or q_max)
            if val < 0 or val > cmax + 1e-6:
                raise ValidationAppError(
                    f"Criterion {cid} marks must be between 0 and {cmax}.",
                    code="MARKS_OUT_OF_RANGE",
                    details={"criterion_id": cid, "max_marks": cmax},
                )
            crit["awarded_marks"] = round(float(val), 4)
        criteria = list(by_id.values()) if len(criteria) == len(criterion_marks) else criteria
        total = round(sum(safe_float(c.get("awarded_marks")) for c in criteria), 4)
        if total > q_max + 1e-6:
            raise ValidationAppError("Criterion marks exceed question maximum.", code="MARKS_OUT_OF_RANGE")
        return criteria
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
    # Previously zero: distribute the new marks across criteria in order up to each max.
    remaining = round(new_awarded, 4)
    for crit in criteria:
        cmax = float(crit.get("max_marks") or 0.0)
        take = round(min(cmax, remaining), 4)
        crit["awarded_marks"] = take
        remaining = round(remaining - take, 4)
    return criteria


# --------------------------------------------------------------------------- declaration
async def declare_results(c: Any, exam_id: str, payload: DeclareResultsRequest, user: dict[str, Any]) -> DeclareResultsResponse:
    """Explicit teacher action: REVIEW_PENDING -> RESULTS_DECLARED (-> GRIEVANCE_PERIOD)."""
    if not payload.confirm:
        raise ValidationAppError("Result declaration requires explicit confirmation.", code="CONFIRMATION_REQUIRED")
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] == lc.RESULTS_DECLARED or exam["status"] == lc.GRIEVANCE_PERIOD:
        raise ConflictError("Results have already been declared for this exam.", code="RESULTS_ALREADY_DECLARED")
    if exam["status"] != lc.REVIEW_PENDING:
        raise InvalidStateTransitionError(
            "Results can only be declared once evaluation is complete and the exam awaits review.",
            code="EXAM_NOT_REVIEW_PENDING",
            details={"status": exam["status"]},
        )
    enrolled = await c.enrollments.list_student_ids(exam["class_id"])
    submissions = await c.submissions.list_by_exam(exam_id)
    by_student = {s["student_id"]: s for s in submissions}
    evaluations = {e["student_id"]: e for e in await c.evaluations.list_by_exam(exam_id)}

    # Gate: every valid frozen submission must have a completed evaluation; unresolved flagged
    # evaluations block declaration until a teacher resolves them with manual marks.
    for student in enrolled:
        sub = by_student.get(student)
        has_valid = bool(sub and sub.get("status") == "FROZEN" and sub.get("current_file_id") and (sub.get("frozen_version") or 0) > 0)
        if not has_valid:
            continue
        ev = evaluations.get(student)
        if ev is None or not ev.get("feedback_completed_at"):
            raise ConflictError(
                "Not all valid submissions have completed evaluations yet.",
                code="EVALUATION_INCOMPLETE",
                details={"student_id": student},
            )
        if ev.get("status") == "NEEDS_REVIEW":
            raise ConflictError(
                "Some evaluations still have unresolved review flags.",
                code="UNRESOLVED_REVIEW_ITEMS",
                details={"student_id": student, "flags": (ev.get("flags") or [])[:10]},
            )
        if ev.get("status") not in {"AUTO_GRADED", "REVIEWED"}:
            raise ConflictError(
                "Some evaluations are not in a declarable state.",
                code="EVALUATION_INCOMPLETE",
                details={"student_id": student, "evaluation_status": ev.get("status")},
            )
    now = c.clock.now()
    declared_count = 0
    absent_count = 0
    notified = 0
    for student in enrolled:
        sub = by_student.get(student)
        has_valid = bool(sub and sub.get("status") == "FROZEN" and sub.get("current_file_id") and (sub.get("frozen_version") or 0) > 0)
        ev = evaluations.get(student) if has_valid else None
        if ev is None:
            absent_count += 1
            await c.results.upsert(
                exam_id,
                student,
                {
                    "org_id": exam["org_id"],
                    "evaluation_id": None,
                    "status": "ABSENT",
                    "total_marks": None,
                    "max_marks": float(exam["max_marks"]),
                    "percentage": None,
                    "question_scores": [],
                    "overall_feedback": "No valid submission was received before the deadline.",
                    "revision": 1,
                    "declared_by": user_id(user),
                    "declared_at": now,
                    "updated_at": now,
                    "archived": False,
                },
            )
            title = f"Result declared (absent): {exam['title']}"
            body = "No valid submission was recorded for this exam before the deadline. Contact your teacher if you believe this is incorrect."
        else:
            declared_count += 1
            await c.results.upsert(
                exam_id,
                student,
                {
                    "org_id": exam["org_id"],
                    "evaluation_id": ev["id"],
                    "status": "DECLARED",
                    "total_marks": float(ev.get("total_marks") or 0.0),
                    "max_marks": float(ev.get("max_marks") or exam["max_marks"]),
                    "percentage": float(ev.get("percentage") or 0.0),
                    "question_scores": _student_question_scores(ev.get("question_scores") or [], include_answers=False),
                    "overall_feedback": ev.get("overall_feedback") or "",
                    "revision": int(ev.get("revision") or 1),
                    "declared_by": user_id(user),
                    "declared_at": now,
                    "updated_at": now,
                    "archived": False,
                },
            )
            title = f"Result declared: {exam['title']}"
            body = (
                f"Your result is now available: {ev.get('total_marks')}/{ev.get('max_marks')} "
                f"({ev.get('percentage')}%). You may raise a grievance for a question before the grievance deadline."
            )
        created = await notify(
            c,
            user_id=student,
            org_id=exam["org_id"],
            notification_type="result_declared",
            title=title,
            body=body,
            now=now,
            dedupe_key=f"results_declared:{exam_id}:{student}",
            data={"exam_id": exam_id, "result_status": "ABSENT" if ev is None else "DECLARED"},
        )
        if created:
            notified += 1
    transitioned = await transition_exam(
        c,
        exam_id,
        lc.RESULTS_DECLARED,
        now=now,
        allowed_from=[lc.REVIEW_PENDING],
        fields={"results_declared_at": now, "results_declared_by": user_id(user)},
        actor=user,
        action="results.declared",
        metadata={
            "declared_count": declared_count,
            "absent_count": absent_count,
            "notified_students": notified,
            "notes": payload.notes[:500],
        },
    )
    final_status = transitioned["status"]
    grievance_deadline = exam.get("grievance_deadline_at")
    if grievance_deadline is None or now < grievance_deadline:
        try:
            final = await transition_exam(
                c,
                exam_id,
                lc.GRIEVANCE_PERIOD,
                now=now,
                allowed_from=[lc.RESULTS_DECLARED],
                fields={"grievance_period_started_at": now},
                actor=user,
                action="exam.grievance_period_opened",
                metadata={"grievance_deadline_at": grievance_deadline.isoformat() if grievance_deadline else None},
            )
            final_status = final["status"]
        except Exception as exc:  # if this transition fails, students still see declared results
            logger.warning("grievance_period_transition_failed", exam_id=exam_id, exc_type=type(exc).__name__)
            final_status = (await c.exams.get(exam_id) or transitioned)["status"]
    if grievance_deadline is not None and now < grievance_deadline:
        for student in enrolled:
            await notify(
                c,
                user_id=student,
                org_id=exam["org_id"],
                notification_type="grievance_window_open",
                title=f"Grievance window open: {exam['title']}",
                body=f"You may raise a grievance for any question until {grievance_deadline.isoformat()}.",
                now=now,
                dedupe_key=f"grievance_window:{exam_id}:{student}",
                data={"exam_id": exam_id, "grievance_deadline_at": grievance_deadline.isoformat()},
            )
    return DeclareResultsResponse(
        exam_id=exam_id,
        exam_status=final_status,
        declared_count=declared_count,
        absent_count=absent_count,
        notified_students=notified,
    )


# --------------------------------------------------------------------------- reads
def _result_out(doc: dict[str, Any]) -> ResultOut:
    return ResultOut.model_validate(doc)


async def my_result(c: Any, exam_id: str, student: dict[str, Any]) -> MyResultResponse:
    exam = await get_exam_for_user(c, exam_id, student)
    await ensure_student_enrolled(c, exam, student)
    if not lc.results_visible(exam["status"]):
        raise PermissionDeniedError(
            "Results for this exam have not been declared yet.",
            code="RESULT_NOT_DECLARED",
            details={"status": exam["status"]},
        )
    result = await c.results.get_by_exam_student(exam_id, user_id(student))
    if result is None:
        raise NotFoundError("No result was recorded for this exam.", code="RESULT_NOT_FOUND")
    return MyResultResponse(
        exam_id=exam_id,
        exam_title=exam["title"],
        status=exam["status"],
        result=_result_out(result),
    )


async def list_results_for_exam(c: Any, exam_id: str, user: dict[str, Any]) -> list[dict[str, Any]]:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    return await c.results.list_by_exam(exam_id)


# --------------------------------------------------------------------------- manual marks
async def patch_manual_marks(c: Any, evaluation_id: str, payload: MarksPatch, user: dict[str, Any]) -> ManualMarksResponse:
    evaluation = await c.evaluations.get(evaluation_id)
    if not evaluation or evaluation.get("org_id") != user.get("org_id"):
        raise NotFoundError("Evaluation not found.", code="EVALUATION_NOT_FOUND")
    exam = await c.exams.get(evaluation["exam_id"])
    if not exam:
        raise NotFoundError("Exam for this evaluation was not found.", code="EXAM_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] == lc.ARCHIVED:
        raise InvalidStateTransitionError("An archived exam cannot be modified.", code="EXAM_ARCHIVED")
    q_no = str(payload.q_no)
    scores = [dict(s) for s in (evaluation.get("question_scores") or [])]
    target = None
    for s in scores:
        if str(s.get("q_no")) == q_no:
            target = s
            break
    if target is None:
        raise ValidationAppError(f"Question {q_no} has no score on this evaluation.", code="QUESTION_SCORE_NOT_FOUND")
    q_max = float(target.get("max_marks") or 0.0)
    if payload.criterion_marks:
        new_awarded = round(sum(float(v) for v in payload.criterion_marks.values()), 4)
        new_awarded = max(0.0, min(q_max, new_awarded))
    elif payload.awarded_marks is not None:
        new_awarded = round(max(0.0, min(q_max, float(payload.awarded_marks))), 4)
    else:
        raise ValidationAppError("Provide awarded_marks or criterion_marks.", code="MARKS_REQUIRED")
    previous_marks = float(target.get("awarded_marks") or 0.0)
    target["criteria"] = _rescale_manual_criteria(target, new_awarded, payload.criterion_marks)
    target["awarded_marks"] = new_awarded
    target["manual_override"] = True
    original_flags = list(target.get("flags") or [])
    if payload.resolve_flag:
        target["status"] = "REVIEWED"
        target["flags"] = []
        target["resolved_flags"] = sorted(set(target.get("resolved_flags") or []) | set(original_flags))
    else:
        target["status"] = "NEEDS_REVIEW"
    target["reviewed_by"] = user_id(user)
    target["reviewed_at"] = c.clock.now()
    target["review_note"] = payload.justification

    now = c.clock.now()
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
    fields = _recompute_evaluation_fields(evaluation, scores, question_docs, exam)
    fields["reviewed_by"] = user_id(user)
    fields["reviewed_at"] = now
    revision_no = int(evaluation.get("revision") or 1) + 1
    revision_entry = {
        "revision": revision_no,
        "type": "manual_marks",
        "q_no": q_no,
        "previous_marks": previous_marks,
        "new_marks": new_awarded,
        "criterion_marks": payload.criterion_marks,
        "justification": payload.justification,
        "edited_by": user_id(user),
        "edited_at": now.isoformat(),
        "evaluation_status_after": fields["status"],
    }
    updated = await c.evaluations.apply_revision(evaluation_id, revision_entry, fields, now)
    if updated is None:
        raise ConflictError("Evaluation could not be updated.", code="EVALUATION_UPDATE_FAILED")
    await c.audit.log(
        action="evaluation.manual_marks_updated",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="evaluation",
        resource_id=evaluation_id,
        exam_id=exam["id"],
        timestamp=now,
        metadata={
            "student_id": evaluation["student_id"],
            "q_no": q_no,
            "previous_marks": previous_marks,
            "new_marks": new_awarded,
            "evaluation_status": fields["status"],
            "total_marks": fields["total_marks"],
            "justification": payload.justification[:500],
            "revision": revision_no,
        },
    )
    if lc.results_visible(exam["status"]):
        await _sync_result_from_evaluation(c, exam, updated, now)
    return ManualMarksResponse(evaluation=EvaluationOut.model_validate(updated))


async def _sync_result_from_evaluation(c: Any, exam: dict[str, Any], evaluation: dict[str, Any], now: Any) -> dict[str, Any]:
    existing = await c.results.get_by_exam_student(exam["id"], evaluation["student_id"])
    result = await c.results.upsert(
        exam["id"],
        evaluation["student_id"],
        {
            "org_id": exam["org_id"],
            "evaluation_id": evaluation["id"],
            "status": "DECLARED",
            "total_marks": float(evaluation.get("total_marks") or 0.0),
            "max_marks": float(evaluation.get("max_marks") or exam["max_marks"]),
            "percentage": float(evaluation.get("percentage") or 0.0),
            "question_scores": _student_question_scores(evaluation.get("question_scores") or [], include_answers=False),
            "overall_feedback": evaluation.get("overall_feedback") or "",
            "revision": int(evaluation.get("revision") or 1),
            "declared_by": (existing or {}).get("declared_by"),
            "declared_at": (existing or {}).get("declared_at") or now,
            "updated_at": now,
            "archived": bool((existing or {}).get("archived", False)),
        },
    )
    if result is None:
        raise ConflictError("Result could not be updated.", code="RESULT_UPDATE_FAILED")
    return result


async def sync_result_after_grievance(c: Any, exam: dict[str, Any], evaluation: dict[str, Any], now: Any) -> dict[str, Any] | None:
    """Update the published result when a grievance changes marks (no-op before declaration)."""
    if not lc.results_visible(exam["status"]):
        return None
    if exam["status"] == lc.ARCHIVED:
        # Archived exams keep results frozen; grievance resolution before archive is expected.
        return await c.results.get_by_exam_student(exam["id"], evaluation["student_id"])
    return await _sync_result_from_evaluation(c, exam, evaluation, now)


# --------------------------------------------------------------------------- exam lists / status
async def exam_submissions_overview(c: Any, exam_id: str, user: dict[str, Any]) -> list[dict[str, Any]]:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    subs = await c.submissions.list_by_exam(exam_id)
    attendance = {a["student_id"]: a for a in await c.attendance.list_by_exam(exam_id)}
    evaluations = {e["student_id"]: e for e in await c.evaluations.list_by_exam(exam_id)}
    results = {r["student_id"]: r for r in await c.results.list_by_exam(exam_id)}
    students = await c.enrollments.list_student_ids(exam["class_id"])
    out: list[dict[str, Any]] = []
    for sid in students:
        sub = next((s for s in subs if s["student_id"] == sid), None)
        ev = evaluations.get(sid)
        att = attendance.get(sid)
        res = results.get(sid)
        out.append(
            {
                "student_id": sid,
                "submission": SubmissionOut.model_validate(sub).model_dump(mode="json") if sub else None,
                "attendance": (att or {}).get("status") or ("PRESENT" if sub and sub.get("current_file_id") else "NOT_RECORDED"),
                "evaluation_id": (ev or {}).get("id"),
                "evaluation_status": (ev or {}).get("status"),
                "total_marks": (ev or {}).get("total_marks"),
                "max_marks": (ev or {}).get("max_marks"),
                "percentage": (ev or {}).get("percentage"),
                "flags": (ev or {}).get("flags") or [],
                "result_status": (res or {}).get("status"),
            }
        )
    return out


async def evaluation_status(c: Any, exam_id: str, user: dict[str, Any]) -> EvaluationStatusOut:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    students = await c.submissions.list_by_exam(exam_id)
    runs = await c.runs.get_by_exam(exam_id)
    evaluations = await c.evaluations.list_by_exam(exam_id)
    attendance = await c.attendance.list_by_exam(exam_id)
    enrolled = await c.enrollments.list_student_ids(exam["class_id"])
    ev_by_student = {e["student_id"]: e for e in evaluations}
    sub_by_student = {s["student_id"]: s for s in students}
    run_by_sub = {r["submission_id"]: r for r in runs}
    rows: list[dict[str, Any]] = []
    for sid in enrolled:
        sub = sub_by_student.get(sid)
        run = run_by_sub.get(sub["id"]) if sub else None
        ev = ev_by_student.get(sid)
        rows.append(
            {
                "student_id": sid,
                "submission_status": (sub or {}).get("status") or "NOT_SUBMITTED",
                "version": (sub or {}).get("version") or 0,
                "run_status": (run or {}).get("status"),
                "evaluation_id": (ev or {}).get("id"),
                "evaluation_status": (ev or {}).get("status"),
                "total_marks": (ev or {}).get("total_marks"),
                "flags": (ev or {}).get("flags") or [],
            }
        )
    return EvaluationStatusOut(
        exam_id=exam_id,
        exam_status=exam["status"],
        total_students=len(enrolled),
        submissions_received=sum(1 for s in students if s.get("current_file_id")),
        absent_recorded=sum(1 for a in attendance if a.get("status") == "ABSENT"),
        runs_total=len(runs),
        runs_pending=sum(1 for r in runs if r.get("status") == "PENDING"),
        runs_running=sum(1 for r in runs if r.get("status") == "RUNNING"),
        runs_completed=sum(1 for r in runs if r.get("status") == "COMPLETED"),
        runs_needs_review=sum(1 for r in runs if r.get("status") == "NEEDS_REVIEW"),
        runs_failed=sum(1 for r in runs if r.get("status") == "FAILED"),
        evaluations_auto_graded=sum(1 for e in evaluations if e.get("status") == "AUTO_GRADED"),
        evaluations_needs_review=sum(1 for e in evaluations if e.get("status") == "NEEDS_REVIEW"),
        evaluations_reviewed=sum(1 for e in evaluations if e.get("status") == "REVIEWED"),
        students=rows,
    )


# --------------------------------------------------------------------------- dashboards
async def teacher_dashboard(c: Any, user: dict[str, Any]) -> TeacherDashboardOut:
    class_ids = await class_ids_for_user(c, user)
    exams = await c.exams.list_for_teacher(user["org_id"], user_id(user), class_ids)
    counts: dict[str, int] = {}
    for e in exams:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    pending = [
        {
            "exam_id": e["id"],
            "title": e["title"],
            "status": e["status"],
            "deadline_at": e["deadline_at"].isoformat() if e.get("deadline_at") else None,
            "results_declared_at": e["results_declared_at"].isoformat() if e.get("results_declared_at") else None,
        }
        for e in exams
        if e["status"] in {lc.OPEN, lc.CLOSED, lc.EVALUATING, lc.REVIEW_PENDING}
    ]
    notifications = await c.notifications.list_for_user(user_id(user), unread_only=True, limit=200)
    recent = [
        {
            "exam_id": e["id"],
            "title": e["title"],
            "status": e["status"],
            "class_id": e.get("class_id"),
            "subject_id": e.get("subject_id"),
            "deadline_at": e["deadline_at"].isoformat() if e.get("deadline_at") else None,
            "updated_at": e["updated_at"].isoformat() if e.get("updated_at") else None,
        }
        for e in exams[:10]
    ]
    return TeacherDashboardOut(
        teacher_id=user_id(user),
        org_id=user["org_id"],
        class_count=len(class_ids),
        exam_counts_by_status=counts,
        pending_review_exams=pending,
        unread_notifications=len(notifications),
        recent_exams=recent,
    )


async def student_dashboard(c: Any, user: dict[str, Any]) -> StudentDashboardOut:
    class_ids = await class_ids_for_user(c, user)
    exams = await c.exams.list_for_student(user["org_id"], class_ids)
    now = c.clock.now()
    visible = [e for e in exams if e["status"] not in {lc.DRAFT, lc.PREPARING, lc.ARCHIVED}]
    open_exams = [
        {
            "exam_id": e["id"],
            "title": e["title"],
            "exam_type": e["exam_type"],
            "deadline_at": e["deadline_at"].isoformat(),
            "opens_at": e["opens_at"].isoformat(),
            "has_question_paper": bool(e.get("question_paper_file_id")),
        }
        for e in visible
        if e["status"] == lc.OPEN and e["deadline_at"] > now
    ]
    upcoming = [
        {
            "exam_id": e["id"],
            "title": e["title"],
            "exam_type": e["exam_type"],
            "opens_at": e["opens_at"].isoformat(),
            "deadline_at": e["deadline_at"].isoformat(),
        }
        for e in visible
        if e["status"] in {lc.DRAFT, lc.PREPARING, lc.READY} and e["opens_at"] > now
    ]
    results = await c.results.list_for_student(user["org_id"], user_id(user))
    visible_ids = {e["id"] for e in visible if lc.results_visible(e["status"])}
    declared = [
        {
            "exam_id": r["exam_id"],
            "status": r["status"],
            "total_marks": r.get("total_marks"),
            "max_marks": r.get("max_marks"),
            "percentage": r.get("percentage"),
            "declared_at": r["declared_at"].isoformat() if r.get("declared_at") else None,
        }
        for r in results
        if r["exam_id"] in visible_ids
    ]
    grievances = await c.grievances.list_for_student(user["org_id"], user_id(user))
    open_grievances = sum(1 for g in grievances if g.get("status") in {"OPEN", "UNDER_REVIEW", "REOPENED"})
    notifications = await c.notifications.list_for_user(user_id(user), unread_only=True, limit=200)
    return StudentDashboardOut(
        student_id=user_id(user),
        org_id=user["org_id"],
        class_count=len(class_ids),
        open_exams=open_exams,
        upcoming_exams=upcoming,
        declared_results=declared,
        open_grievances=open_grievances,
        unread_notifications=len(notifications),
    )


__all__ = [
    "declare_results",
    "evaluation_status",
    "exam_submissions_overview",
    "list_results_for_exam",
    "my_result",
    "patch_manual_marks",
    "student_dashboard",
    "sync_result_after_grievance",
    "teacher_dashboard",
]
