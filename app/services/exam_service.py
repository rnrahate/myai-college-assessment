"""Exam management: creation, editable metadata, question correction, rubric review/approval."""

from __future__ import annotations

import contextlib
from typing import Any

from ai_engine.deps import GraphDeps
from app.core.exceptions import (
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationAppError,
)
from app.core.ids import new_id
from app.core.logging import get_logger
from app.domain import lifecycle as lc
from app.domain.marks import validate_rubric_totals
from app.schemas.exam import (
    ExamCreate,
    ExamOut,
    ExamStudentOut,
    ExamUpdate,
    QuestionsCorrectRequest,
)
from app.schemas.grading import (
    ApproveResponse,
    RubricApproveRequest,
    RubricOut,
    RubricUpdate,
)
from app.services.access import (
    class_ids_for_user,
    ensure_student_enrolled,
    ensure_teacher_owns_class,
    ensure_teacher_owns_exam,
    get_exam_for_user,
    user_id,
)

logger = get_logger(__name__)


def _policy_dict(payload_policy: Any) -> dict[str, Any]:
    policy = payload_policy.model_dump() if hasattr(payload_policy, "model_dump") else dict(payload_policy or {})
    return policy


def _exam_out(exam: dict[str, Any]) -> ExamOut:
    return ExamOut.model_validate(exam)


# --------------------------------------------------------------------------- CRUD
async def create_exam(c: Any, payload: ExamCreate, user: dict[str, Any]) -> ExamOut:
    org_id = user["org_id"]
    subject = await c.subjects.get(payload.subject_id)
    if not subject or subject.get("org_id") != org_id:
        raise NotFoundError("Subject not found.", code="SUBJECT_NOT_FOUND")
    klass = await c.classes.get(payload.class_id)
    if not klass or klass.get("org_id") != org_id:
        raise NotFoundError("Class not found.", code="CLASS_NOT_FOUND")
    await ensure_teacher_owns_class(c, klass, user)
    if klass.get("subject_id") and klass["subject_id"] != payload.subject_id:
        raise ValidationAppError(
            "The selected class does not belong to the selected subject.",
            code="CLASS_SUBJECT_MISMATCH",
        )
    now = c.clock.now()
    policy = _policy_dict(payload.policy)
    exam = await c.exams.create(
        {
            "id": new_id("exam"),
            "org_id": org_id,
            "subject_id": payload.subject_id,
            "class_id": payload.class_id,
            "title": payload.title.strip(),
            "exam_type": payload.exam_type,
            "max_marks": float(payload.max_marks),
            "instructions": payload.instructions,
            "opens_at": payload.opens_at,
            "deadline_at": payload.deadline_at,
            "grievance_deadline_at": payload.grievance_deadline_at,
            "policy": policy,
            "status": lc.DRAFT,
            "created_by": user_id(user),
            "created_at": now,
            "updated_at": now,
            "question_paper_file_id": None,
            "answer_key_file_id": None,
            "question_paper_document_id": None,
            "answer_key_document_id": None,
            "active_rubric_id": None,
            "pending_rubric_id": None,
            "rubric_version": 0,
            "questions_version": 0,
            "knowledge_version": 0,
            "validation_warnings": [],
            "opened_at": None,
            "closed_at": None,
            "results_declared_at": None,
            "archived_at": None,
            "tavily_enabled": bool(policy.get("allow_tavily", False)),
            "preparation_job_id": None,
        }
    )
    await c.audit.log(
        action="exam.created",
        org_id=org_id,
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="exam",
        resource_id=exam["id"],
        exam_id=exam["id"],
        timestamp=now,
        metadata={"title": exam["title"], "class_id": exam["class_id"], "subject_id": exam["subject_id"]},
    )
    return _exam_out(exam)


async def update_exam(c: Any, exam_id: str, payload: ExamUpdate, user: dict[str, Any]) -> ExamOut:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    status = exam["status"]
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        return _exam_out(exam)
    fields: dict[str, Any] = {}
    for key, value in changes.items():
        if key in {"policy", "tavily_enabled"}:
            continue
        if value is not None:
            if not lc.field_editable(key, status):
                raise InvalidStateTransitionError(
                    f"Field '{key}' cannot be edited while the exam is {status}.",
                    code="FIELD_NOT_EDITABLE",
                    details={"field": key, "status": status},
                )
            fields[key] = value
    if "tavily_enabled" in changes and changes["tavily_enabled"] is not None:
        if not lc.field_editable("tavily_enabled", status):
            raise InvalidStateTransitionError(
                "tavily_enabled cannot be edited in the current exam state.",
                code="FIELD_NOT_EDITABLE",
                details={"field": "tavily_enabled", "status": status},
            )
        fields["tavily_enabled"] = bool(changes["tavily_enabled"])
    if changes.get("policy") is not None:
        if not lc.field_editable("policy", status):
            raise InvalidStateTransitionError(
                "Exam policy cannot be edited in the current exam state.",
                code="FIELD_NOT_EDITABLE",
                details={"field": "policy", "status": status},
            )
        policy = dict(changes["policy"])
        fields["policy"] = policy
        if "tavily_enabled" not in fields:
            fields["tavily_enabled"] = bool(policy.get("allow_tavily", False))
    opens = fields.get("opens_at", exam["opens_at"])
    deadline = fields.get("deadline_at", exam["deadline_at"])
    grievance = fields.get("grievance_deadline_at", exam["grievance_deadline_at"])
    if not (opens < deadline < grievance):
        raise ValidationAppError(
            "Dates must satisfy opens_at < deadline_at < grievance_deadline_at.",
            code="INVALID_EXAM_DATES",
        )
    now = c.clock.now()
    updated = await c.exams.update_fields(exam_id, fields, now, allowed_statuses=[status])
    if updated is None:
        raise ConflictError("Exam state changed concurrently; retry the update.", code="EXAM_STATE_CONFLICT")
    await c.audit.log(
        action="exam.updated",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="exam",
        resource_id=exam_id,
        exam_id=exam_id,
        timestamp=now,
        metadata={"fields": sorted(fields.keys())},
    )
    return _exam_out(updated)


async def get_exam(c: Any, exam_id: str, user: dict[str, Any]) -> ExamOut:
    exam = await get_exam_for_user(c, exam_id, user)
    if user.get("role") == "student":
        await ensure_student_enrolled(c, exam, user)
        if exam["status"] in {lc.DRAFT, lc.PREPARING}:
            raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    else:
        await ensure_teacher_owns_exam(c, exam, user)
    return _exam_out(exam)


async def list_teacher_exams(c: Any, user: dict[str, Any]) -> list[ExamOut]:
    class_ids = await class_ids_for_user(c, user)
    exams = await c.exams.list_for_teacher(user["org_id"], user_id(user), class_ids)
    return [_exam_out(e) for e in exams]


_STUDENT_HIDDEN_STATUSES = {lc.DRAFT, lc.PREPARING, lc.ARCHIVED}


async def list_student_exams(c: Any, user: dict[str, Any]) -> list[ExamStudentOut]:
    class_ids = await class_ids_for_user(c, user)
    exams = await c.exams.list_for_student(user["org_id"], class_ids)
    out: list[ExamStudentOut] = []
    for e in exams:
        if e.get("status") in _STUDENT_HIDDEN_STATUSES:
            continue
        sub = await c.submissions.get_by_exam_student(e["id"], user_id(user))
        declared = (
            lc.results_visible(e["status"])
            and await c.results.get_by_exam_student(e["id"], user_id(user)) is not None
        )
        out.append(
            ExamStudentOut(
                id=e["id"],
                title=e["title"],
                exam_type=e["exam_type"],
                subject_id=e["subject_id"],
                max_marks=float(e["max_marks"]),
                instructions=e.get("instructions", ""),
                opens_at=e["opens_at"],
                deadline_at=e["deadline_at"],
                grievance_deadline_at=e["grievance_deadline_at"],
                status=e["status"],
                has_question_paper=bool(e.get("question_paper_file_id")),
                submission_id=(sub or {}).get("id"),
                submission_status=(sub or {}).get("status"),
                result_declared=declared,
            )
        )
    return out


# --------------------------------------------------------------------------- questions
async def list_questions(c: Any, exam_id: str, user: dict[str, Any], *, version: int | None = None) -> dict[str, Any]:
    exam = await get_exam_for_user(c, exam_id, user)
    if user.get("role") == "student":
        await ensure_student_enrolled(c, exam, user)
        raise NotFoundError("Questions are not available to students.", code="QUESTIONS_NOT_AVAILABLE")
    await ensure_teacher_owns_exam(c, exam, user)
    ver = int(version or exam.get("questions_version") or 0)
    if ver <= 0:
        return {"questions": [], "version": 0, "validation_warnings": list(exam.get("validation_warnings") or [])}
    docs = await c.questions.list_version(exam_id, ver)
    return {
        "questions": [
            {
                "id": q["id"],
                "q_no": str(q["q_no"]),
                "parent_q_no": q.get("parent_q_no"),
                "text": q.get("text", ""),
                "max_marks": float(q.get("max_marks") or 0),
                "question_type": q.get("question_type", "short_theory"),
                "optional": bool(q.get("optional", False)),
                "optional_group": q.get("optional_group"),
                "answer_text": q.get("answer_text"),
                "accepted_answers": list(q.get("accepted_answers") or []),
                "source_refs": list(q.get("source_refs") or []),
                "version": int(q.get("version") or ver),
                "order": int(q.get("order") or 0),
            }
            for q in docs
        ],
        "version": ver,
        "validation_warnings": list(exam.get("validation_warnings") or []),
    }


async def correct_questions(c: Any, exam_id: str, payload: QuestionsCorrectRequest, user: dict[str, Any]) -> dict[str, Any]:
    """Teacher correction of extracted questions before rubric approval (creates a new version)."""
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    if exam["status"] not in {lc.PREPARING, lc.READY}:
        raise InvalidStateTransitionError(
            "Questions can only be corrected while the exam is in PREPARING or READY.",
            code="QUESTIONS_LOCKED",
            details={"status": exam["status"]},
        )
    current_version = int(exam.get("questions_version") or 0)
    if current_version <= 0:
        raise ValidationAppError("No extracted questions exist yet.", code="QUESTIONS_NOT_AVAILABLE")
    docs = await c.questions.list_version(exam_id, current_version)
    by_qno = {str(q["q_no"]): dict(q) for q in docs}
    corrections: list[Any] = list(payload.questions)
    touched: list[str] = []
    for corr in corrections:
        q_no = str(corr.q_no)
        item = by_qno.get(q_no)
        if item is None:
            raise ValidationAppError(f"Question {q_no} does not exist.", code="QUESTION_NOT_FOUND")
        updates = corr.model_dump(exclude_unset=True)
        updates.pop("q_no", None)
        for key, value in updates.items():
            if value is not None:
                item[key] = value
        item.pop("id", None)
        item["corrected_by"] = user_id(user)
        touched.append(q_no)
    now = c.clock.now()
    new_version = current_version + 1
    items = [by_qno[str(q["q_no"])] for q in docs]
    await c.questions.replace_version(exam_id=exam_id, org_id=exam["org_id"], version=new_version, items=items, now=now)
    warnings = [*list(exam.get("validation_warnings") or []), f"Teacher corrected question(s) {', '.join(touched)} (version {new_version})."]
    await c.exams.update_fields(exam_id, {"questions_version": new_version, "validation_warnings": warnings[-50:]}, now)
    await c.audit.log(
        action="questions.corrected",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="exam",
        resource_id=exam_id,
        exam_id=exam_id,
        timestamp=now,
        metadata={"from_version": current_version, "to_version": new_version, "questions": touched[:50]},
    )
    return {
        "questions": [by_qno[str(q["q_no"])] for q in docs],
        "version": new_version,
        "validation_warnings": warnings[-50:],
    }


# --------------------------------------------------------------------------- rubrics
def _rubric_out(r: dict[str, Any]) -> RubricOut:
    return RubricOut.model_validate(r)


async def list_rubrics(c: Any, exam_id: str, user: dict[str, Any]) -> list[RubricOut]:
    exam = await get_exam_for_user(c, exam_id, user)
    await ensure_teacher_owns_exam(c, exam, user)
    rubrics = await c.rubrics.list_for_exam(exam_id)
    return [_rubric_out(r) for r in rubrics]


async def get_rubric(c: Any, rubric_id: str, user: dict[str, Any]) -> dict[str, Any]:
    rubric = await c.rubrics.get(rubric_id)
    if not rubric or rubric.get("org_id") != user.get("org_id"):
        raise NotFoundError("Rubric not found.", code="RUBRIC_NOT_FOUND")
    exam = await c.exams.get(rubric["exam_id"])
    if not exam:
        raise NotFoundError("Exam for this rubric was not found.", code="EXAM_NOT_FOUND")
    if user.get("role") == "student":
        raise NotFoundError("Rubric not found.", code="RUBRIC_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    return rubric


async def update_rubric(c: Any, rubric_id: str, payload: RubricUpdate, user: dict[str, Any]) -> RubricOut:
    rubric = await get_rubric(c, rubric_id, user)
    exam = await c.exams.get(rubric["exam_id"])
    if not exam:
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    if rubric.get("status") != "PROPOSED":
        raise ConflictError(
            "Only a proposed rubric awaiting approval can be edited.",
            code="RUBRIC_NOT_EDITABLE",
            details={"status": rubric.get("status")},
        )
    if exam["status"] not in {lc.PREPARING, lc.READY}:
        raise InvalidStateTransitionError(
            "Rubric cannot be edited in the current exam state.",
            code="RUBRIC_NOT_EDITABLE",
            details={"exam_status": exam["status"]},
        )
    now = c.clock.now()
    fields: dict[str, Any] = {}
    if payload.questions is not None:
        questions = [q.model_dump() for q in payload.questions]
        mandatory_total = 0.0
        optional_groups: dict[str, float] = {}
        for rq in questions:
            if rq.get("optional"):
                grp = rq.get("optional_group") or f"__single_{rq['q_no']}"
                optional_groups[grp] = max(optional_groups.get(grp, 0.0), float(rq["max_marks"]))
            else:
                mandatory_total += float(rq["max_marks"])
        total = round(mandatory_total + sum(optional_groups.values()), 4)
        warnings = validate_rubric_totals(questions, float(exam["max_marks"]))
        fields["questions"] = questions
        fields["total_marks"] = total
        fields["validation_warnings"] = [*list(rubric.get("validation_warnings") or []), *warnings][-50:]
    if payload.notes is not None:
        fields["notes"] = payload.notes
    if not fields:
        return _rubric_out(rubric)
    updated = await c.rubrics.update_draft(rubric_id, fields, now)
    if updated is None:
        raise ConflictError("Rubric is no longer editable.", code="RUBRIC_NOT_EDITABLE")
    await c.audit.log(
        action="rubric.updated",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="rubric",
        resource_id=rubric_id,
        exam_id=exam["id"],
        timestamp=now,
        metadata={"version": rubric.get("version"), "fields": sorted(fields.keys())},
    )
    return _rubric_out(updated)


async def approve_rubric(c: Any, rubric_id: str, payload: RubricApproveRequest, user: dict[str, Any]) -> ApproveResponse:
    """Explicit teacher approval: activates the rubric, approves knowledge, PREPARING -> READY.

    The decision is persisted first, then the paused teacher-preparation graph is resumed so
    the audit trail closes even if the worker/resume is temporarily unavailable.
    """
    rubric = await get_rubric(c, rubric_id, user)
    exam = await c.exams.get(rubric["exam_id"])
    if not exam:
        raise NotFoundError("Exam not found.", code="EXAM_NOT_FOUND")
    await ensure_teacher_owns_exam(c, exam, user)
    if rubric.get("status") == "APPROVED":
        raise ConflictError("Rubric is already approved.", code="RUBRIC_ALREADY_APPROVED")
    if rubric.get("status") != "PROPOSED":
        raise ConflictError(
            "Only a proposed rubric can be approved.",
            code="RUBRIC_NOT_APPROVABLE",
            details={"status": rubric.get("status")},
        )
    if exam["status"] != lc.PREPARING:
        raise InvalidStateTransitionError(
            "Approval requires an exam in PREPARING state.",
            code="EXAM_NOT_PREPARING",
            details={"status": exam["status"]},
        )
    now = c.clock.now()
    notes = payload.notes.strip()
    # Notes must be written while the rubric is still PROPOSED (update_draft is status-guarded).
    if notes:
        await c.rubrics.update_draft(rubric_id, {"notes": notes}, now)
    approved = await c.rubrics.approve(rubric_id, user_id(user), now)
    if approved is None:
        raise ConflictError("Rubric was already processed by another request.", code="RUBRIC_ALREADY_PROCESSED")
    knowledge_version = int(exam.get("knowledge_version") or 0)
    knowledge_approved = 0
    if knowledge_version > 0:
        knowledge_approved = await c.knowledge.set_approved(exam["id"], knowledge_version, True, now)
    await c.exams.update_fields(
        exam["id"],
        {
            "active_rubric_id": rubric_id,
            "pending_rubric_id": None,
            "rubric_version": int(rubric.get("version") or 0),
        },
        now,
    )
    from app.services.lifecycle_service import transition_exam

    ready_exam = await transition_exam(
        c,
        exam["id"],
        lc.READY,
        now=now,
        allowed_from=[lc.PREPARING],
        fields={"rubric_approved_at": now, "rubric_approved_by": user_id(user), "ready_at": now},
        actor=user,
        action="exam.ready",
        metadata={"rubric_id": rubric_id, "rubric_version": rubric.get("version"), "notes": notes[:500]},
    )
    await c.audit.log(
        action="rubric.approved",
        org_id=exam["org_id"],
        actor_id=user_id(user),
        actor_role=user.get("role"),
        resource_type="rubric",
        resource_id=rubric_id,
        exam_id=exam["id"],
        timestamp=now,
        metadata={
            "version": rubric.get("version"),
            "knowledge_version": knowledge_version,
            "knowledge_chunks_approved": knowledge_approved,
            "notes": notes[:500],
        },
    )
    # Best-effort graph resume: DB state above is authoritative; resume records the decision in
    # the checkpointed workflow and emits completion progress.
    await _resume_teacher_graph(c, exam, rubric, user, now)
    fresh_rubric = await c.rubrics.get(rubric_id) or approved
    return ApproveResponse(
        rubric=_rubric_out(fresh_rubric),
        exam_status=ready_exam.get("status", lc.READY),
        exam_ready=ready_exam.get("status") == lc.READY,
    )


async def _resume_teacher_graph(c: Any, exam: dict[str, Any], rubric: dict[str, Any], user: dict[str, Any], now: Any) -> None:
    thread_id = f"teacher:{exam['id']}"
    job_id = exam.get("preparation_job_id")
    deps = GraphDeps(container=c, job_id=job_id, workflow_id=thread_id, exam_id=exam["id"], org_id=exam["org_id"])
    try:
        await c.runner.run(
            "master",
            {},
            thread_id=thread_id,
            deps=deps,
            resume={
                "status": "APPROVED",
                "rubric_id": rubric["id"],
                "approved_by": user_id(user),
                "approved_at": now.isoformat(),
            },
        )
        await c.exams.update_fields(exam["id"], {"preparation_thread_resumed_at": c.clock.now()}, c.clock.now())
    except Exception as exc:  # resume is best-effort; approval is already durable
        logger.warning(
            "teacher_graph_resume_failed",
            exam_id=exam["id"],
            rubric_id=rubric["id"],
            exc_type=type(exc).__name__,
        )
        with contextlib.suppress(Exception):
            await c.exams.update_fields(exam["id"], {"preparation_resume_pending": True}, c.clock.now())


__all__ = [
    "approve_rubric",
    "correct_questions",
    "create_exam",
    "get_exam",
    "get_rubric",
    "list_questions",
    "list_rubrics",
    "list_student_exams",
    "list_teacher_exams",
    "update_exam",
    "update_rubric",
]
