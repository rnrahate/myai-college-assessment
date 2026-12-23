"""Idempotent database collection + index initialization.

Never drops or overwrites existing data or indexes. Creates only missing
collections and indexes by name/keys; adding a new index never modifies
unrelated ones.
"""

from __future__ import annotations

from typing import Any

from pymongo import ASCENDING, DESCENDING, IndexModel

# Collection names required by the design (§8 of the master prompt).
COLLECTIONS: list[str] = [
    "organizations",
    "users",
    "sessions",
    "subjects",
    "classes",
    "enrollments",
    "exams",
    "questions",
    "answer_keys",
    "rubrics",
    "knowledge_chunks",
    "documents",
    "submissions",
    "extracted_answers",
    "evaluation_runs",
    "evaluations",
    "results",
    "attendance",
    "jobs",
    "progress_events",
    "notifications",
    "grievances",
    "audit_logs",
    "api_usage",
    "counters",
    # Runtime support collections (agent artifacts, OCR remote-job tracking, exam-scoped caches).
    "agent_artifacts",
    "ocr_remote_jobs",
    "agent_cache",
]


def _idx(keys: list[tuple[str, int]], name: str, **kwargs: Any) -> IndexModel:
    return IndexModel(keys, name=name, **kwargs)


INDEX_SPECS: dict[str, list[IndexModel]] = {
    "organizations": [
        _idx([("slug", ASCENDING)], "ux_org_slug", unique=True),
    ],
    "users": [
        _idx([("email", ASCENDING)], "ux_user_email", unique=True),
        _idx([("org_id", ASCENDING), ("role", ASCENDING)], "ix_user_org_role"),
    ],
    "sessions": [
        _idx([("user_id", ASCENDING)], "ix_session_user"),
        _idx([("expires_at", ASCENDING)], "ttl_session_expiry", expireAfterSeconds=0),
    ],
    "subjects": [
        _idx([("org_id", ASCENDING), ("code", ASCENDING)], "ux_subject_org_code", unique=True),
    ],
    "classes": [
        _idx([("org_id", ASCENDING), ("subject_id", ASCENDING)], "ix_class_org_subject"),
        _idx([("teacher_ids", ASCENDING)], "ix_class_teachers"),
    ],
    "enrollments": [
        _idx([("class_id", ASCENDING), ("student_id", ASCENDING)], "ux_enrollment_class_student", unique=True),
        _idx([("student_id", ASCENDING)], "ix_enrollment_student"),
    ],
    "exams": [
        _idx([("org_id", ASCENDING), ("status", ASCENDING), ("deadline_at", ASCENDING)], "ix_exam_org_status_deadline"),
        _idx([("org_id", ASCENDING), ("created_by", ASCENDING)], "ix_exam_creator"),
        _idx([("class_id", ASCENDING)], "ix_exam_class"),
        _idx([("status", ASCENDING), ("opens_at", ASCENDING)], "ix_exam_status_opens"),
        _idx([("status", ASCENDING), ("deadline_at", ASCENDING)], "ix_exam_status_deadline"),
        _idx([("status", ASCENDING), ("grievance_deadline_at", ASCENDING)], "ix_exam_status_grievance"),
    ],
    "documents": [
        _idx([("exam_id", ASCENDING), ("kind", ASCENDING)], "ix_document_exam_kind"),
        _idx([("owner_id", ASCENDING), ("uploaded_at", DESCENDING)], "ix_document_owner"),
        _idx([("file_id", ASCENDING)], "ux_document_file", unique=True),
        _idx([("sha256", ASCENDING)], "ix_document_sha256"),
    ],
    "questions": [
        _idx([("exam_id", ASCENDING), ("version", ASCENDING), ("order", ASCENDING)], "ux_question_exam_version_order", unique=True),
    ],
    "answer_keys": [
        _idx([("exam_id", ASCENDING), ("version", ASCENDING)], "ix_answerkey_exam_version"),
    ],
    "rubrics": [
        _idx([("exam_id", ASCENDING), ("version", ASCENDING)], "ux_rubric_exam_version", unique=True),
        _idx([("exam_id", ASCENDING), ("status", ASCENDING)], "ix_rubric_exam_status"),
    ],
    "knowledge_chunks": [
        _idx(
            [("exam_id", ASCENDING), ("knowledge_version", ASCENDING), ("q_no", ASCENDING), ("chunk_index", ASCENDING)],
            "ux_knowledge_exam_version_q_chunk",
            unique=True,
        ),
        _idx([("org_id", ASCENDING), ("subject_id", ASCENDING), ("exam_id", ASCENDING)], "ix_knowledge_scope"),
        _idx(
            [("organization_id", ASCENDING), ("subject_id", ASCENDING), ("exam_id", ASCENDING), ("knowledge_version", ASCENDING), ("approved", ASCENDING)],
            "ix_knowledge_vector_filter",
        ),
    ],
    "agent_artifacts": [
        _idx([("exam_id", ASCENDING), ("kind", ASCENDING)], "ix_artifact_exam_kind"),
        _idx([("workflow_id", ASCENDING)], "ix_artifact_workflow"),
    ],
    "ocr_remote_jobs": [
        _idx([("provider", ASCENDING)], "ix_ocrjob_provider"),
    ],
    "agent_cache": [
        _idx([("value.exam_id", ASCENDING)], "ix_cache_exam"),
    ],
    "submissions": [
        _idx([("exam_id", ASCENDING), ("student_id", ASCENDING)], "ux_submission_exam_student", unique=True),
        _idx([("exam_id", ASCENDING), ("status", ASCENDING)], "ix_submission_exam_status"),
    ],
    "extracted_answers": [
        _idx([("evaluation_run_id", ASCENDING)], "ux_extracted_run", unique=True),
        _idx([("submission_id", ASCENDING)], "ix_extracted_submission"),
    ],
    "evaluation_runs": [
        _idx([("idempotency_key", ASCENDING)], "ux_evalrun_idempotency", unique=True),
        _idx([("exam_id", ASCENDING), ("status", ASCENDING)], "ix_evalrun_exam_status"),
        _idx([("submission_id", ASCENDING)], "ix_evalrun_submission"),
        _idx([("job_id", ASCENDING)], "ix_evalrun_job"),
    ],
    "evaluations": [
        _idx([("exam_id", ASCENDING), ("student_id", ASCENDING)], "ux_evaluation_exam_student", unique=True),
        _idx([("evaluation_run_id", ASCENDING)], "ux_evaluation_run", unique=True),
        _idx([("exam_id", ASCENDING), ("status", ASCENDING)], "ix_evaluation_exam_status"),
    ],
    "results": [
        _idx([("exam_id", ASCENDING), ("student_id", ASCENDING)], "ux_result_exam_student", unique=True),
        _idx([("org_id", ASCENDING), ("student_id", ASCENDING), ("declared_at", DESCENDING)], "ix_result_student"),
    ],
    "attendance": [
        _idx([("exam_id", ASCENDING), ("student_id", ASCENDING)], "ux_attendance_exam_student", unique=True),
    ],
    "jobs": [
        _idx([("idempotency_key", ASCENDING)], "ux_job_idempotency", unique=True),
        _idx([("status", ASCENDING), ("next_attempt_at", ASCENDING)], "ix_job_status_next"),
        _idx([("status", ASCENDING), ("lease_expires_at", ASCENDING)], "ix_job_status_lease"),
        _idx([("exam_id", ASCENDING), ("type", ASCENDING)], "ix_job_exam_type"),
    ],
    "progress_events": [
        _idx([("job_id", ASCENDING), ("seq", ASCENDING)], "ux_progress_job_seq", unique=True),
        _idx([("job_id", ASCENDING), ("timestamp", ASCENDING)], "ix_progress_job_time"),
    ],
    "notifications": [
        _idx([("dedupe_key", ASCENDING)], "ux_notification_dedupe", unique=True, sparse=True),
        _idx([("user_id", ASCENDING), ("read", ASCENDING), ("created_at", DESCENDING)], "ix_notification_user"),
    ],
    "grievances": [
        _idx([("exam_id", ASCENDING), ("student_id", ASCENDING), ("q_no", ASCENDING)], "ix_grievance_exam_student_q"),
        _idx([("exam_id", ASCENDING), ("status", ASCENDING)], "ix_grievance_exam_status"),
        _idx([("student_id", ASCENDING), ("created_at", DESCENDING)], "ix_grievance_student"),
    ],
    "audit_logs": [
        _idx([("exam_id", ASCENDING), ("timestamp", ASCENDING)], "ix_audit_exam_time"),
        _idx([("resource_type", ASCENDING), ("resource_id", ASCENDING), ("timestamp", ASCENDING)], "ix_audit_resource"),
    ],
    "api_usage": [
        _idx([("exam_id", ASCENDING), ("created_at", ASCENDING)], "ix_usage_exam"),
        _idx([("job_id", ASCENDING)], "ix_usage_job"),
        _idx([("org_id", ASCENDING), ("created_at", DESCENDING)], "ix_usage_org"),
    ],
}


async def init_database(db: Any, bucket_name: str = "fs") -> dict[str, Any]:
    """Create missing collections and indexes. Idempotent and non-destructive."""
    existing = set(await db.list_collection_names())
    created_collections: list[str] = []
    for name in COLLECTIONS:
        if name not in existing:
            try:
                await db.create_collection(name)
                created_collections.append(name)
            except Exception:
                # Collection may have been created concurrently; re-check.
                if name not in set(await db.list_collection_names()):
                    raise
    # GridFS collections (created on first upload normally; ensure they exist for index management).
    for gf in (f"{bucket_name}.files", f"{bucket_name}.chunks"):
        if gf not in await db.list_collection_names():
            try:
                await db.create_collection(gf)
                created_collections.append(gf)
            except Exception:
                pass
    created_indexes: list[str] = []
    for coll_name, models in INDEX_SPECS.items():
        coll = db[coll_name]
        # PyMongo Async: `list_indexes()` is a coroutine returning an AsyncCommandCursor.
        existing_cursor = await coll.list_indexes()
        existing_indexes = {ix["name"] for ix in await existing_cursor.to_list(length=200)}
        new_models = [m for m in models if m.document["name"] not in existing_indexes]
        if new_models:
            names = await coll.create_indexes(new_models)
            created_indexes.extend(f"{coll_name}.{n}" for n in names)
    # GridFS metadata helpers (non-unique).
    try:
        files = db[f"{bucket_name}.files"]
        gf_cursor = await files.list_indexes()
        existing_gf = {ix["name"] for ix in await gf_cursor.to_list(length=50)}
        if "ix_fs_exam_kind" not in existing_gf:
            await files.create_index([("metadata.exam_id", ASCENDING), ("metadata.kind", ASCENDING)], name="ix_fs_exam_kind")
            created_indexes.append(f"{bucket_name}.files.ix_fs_exam_kind")
    except Exception:
        pass
    return {
        "database": db.name,
        "collections_checked": len(COLLECTIONS),
        "collections_created": created_collections,
        "indexes_created": created_indexes,
        "ok": True,
    }
