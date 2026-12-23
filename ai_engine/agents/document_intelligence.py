"""Document intelligence nodes: content inspection, adaptive OCR loop, extraction finalisation.

Subgraph shape:
    START -> prepare_document -> route_ocr_pages --(pending)--> ocr_page -> route_ocr_pages
                                              \\--(none)-----> finalize_document -> END
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import get_graph_deps
from ai_engine.guardrails.completion_validator import validate_extraction_artifact
from ai_engine.state.assessment_state import AssessmentState
from ai_engine.streaming import events as ev
from ai_engine.tools.native_extraction import extract_document, get_page_ocr_input
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger
from infrastructure.observability.tracing import get_observability

logger = get_logger(__name__)

_DETECTED_BY_EXT = {".pdf": "pdf", ".docx": "docx", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}


async def _load_document(deps: Any, document_id: str) -> tuple[dict[str, Any], bytes, str]:
    c = deps.container
    doc = await c.documents.get(document_id)
    if not doc:
        raise NotFoundError("Document referenced by the workflow was not found.", details={"document_id": document_id})
    data = await c.gridfs.get_bytes(doc["file_id"])
    if data is None:
        raise NotFoundError("Document binary is missing from GridFS.", details={"document_id": document_id})
    detected = doc.get("detected_type")
    if not detected:
        ext = "." + doc["filename"].rsplit(".", 1)[-1].lower() if "." in doc["filename"] else ""
        detected = _DETECTED_BY_EXT.get(ext, "pdf")
    return doc, data, detected


async def prepare_document(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    c = deps.container
    document_id = state.get("document_id") or ""
    doc, data, detected = await _load_document(deps, document_id)
    obs = get_observability(c)
    if obs is not None:
        with obs.span(
            "document.inspect",
            metadata={"document_id": doc["id"], "exam_id": doc.get("exam_id"), "detected_type": detected},
        ):
            info = extract_document(data, detected, max_pages=c.settings.upload_max_pages)
    else:
        info = extract_document(data, detected, max_pages=c.settings.upload_max_pages)
    pages = info["pages"]
    artifact_id = f"extraction:{doc['id']}"
    now = deps.clock.now()
    artifact = {
        "kind": "document_extraction",
        "document_id": doc["id"],
        "exam_id": doc.get("exam_id"),
        "org_id": doc.get("org_id"),
        "filename": doc.get("filename"),
        "sha256": doc.get("sha256"),
        "detected_type": detected,
        "mode": c.settings.ai_mode,
        "total_pages": info["total_pages"],
        "pages": pages,
        "text": "\n\n".join(p["text"] for p in pages if p["text"]).strip(),
        "unresolved_pages": [],
        "warnings": list(info["warnings"]),
        "created_at": now,
    }
    await deps.artifacts.save(
        artifact_id,
        kind="document_extraction",
        data=artifact,
        org_id=doc.get("org_id"),
        exam_id=doc.get("exam_id"),
        workflow_id=deps.workflow_id,
        created_at=now,
    )
    pending = list(info["needs_ocr_pages"])
    pages_done = {
        str(p["page_no"]): {
            "source_kind": p["source_kind"],
            "status": "pending_ocr" if p["needs_ocr"] else "native",
            "reason": p["reason"],
        }
        for p in pages
    }
    native_count = sum(1 for p in pages if not p["needs_ocr"])
    await deps.emit(
        ev.STAGE_NATIVE,
        ev.STATUS_COMPLETED,
        f"Inspected {info['total_pages']} page(s): {native_count} usable natively, {len(pending)} need OCR.",
        completed=info["total_pages"],
        total=info["total_pages"],
        pages_total=info["total_pages"],
        pages_resolved=native_count,
    )
    barriers = [f"document {doc['id']}: page {p} needs OCR" for p in pending[:3]]
    return {
        "extraction_artifact_id": artifact_id,
        "page_count": info["total_pages"],
        "ocr_pending_pages": pending,
        "pages_done": pages_done,
        "document_kind": doc.get("kind"),
        "exam_id": state.get("exam_id") or doc.get("exam_id"),
        "needs_review_reasons": barriers,
        "extraction_summary": {
            "artifact_id": artifact_id,
            "total_pages": info["total_pages"],
            "native_pages": native_count,
            "ocr_required_pages": len(pending),
        },
        "completed_actions": [*state.get("completed_actions", []), f"prepare_document:{doc['id']}"],
    }


def route_ocr_pages(state: AssessmentState) -> str:
    return "ocr_page" if state.get("ocr_pending_pages") else "finalize_document"


async def ocr_page(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    settings = deps.settings
    artifact_id = state["extraction_artifact_id"]
    artifact = await deps.artifacts.get(artifact_id)
    pending = list(state.get("ocr_pending_pages") or [])
    if artifact is None or not pending:
        return {"ocr_pending_pages": [] if pending == [] else pending[1:]}
    page_no = int(pending[0])
    remaining = pending[1:]
    pages_done_existing = dict(state.get("pages_done") or {})
    # Checkpoint resume guard: skip pages that already resolved via native extraction or OCR.
    prev_page = pages_done_existing.get(str(page_no)) or {}
    if prev_page.get("status") in {"resolved", "fallback", "native"}:
        return {
            "ocr_pending_pages": remaining,
            "completed_actions": [*state.get("completed_actions", []), f"ocr_page_skipped:{page_no}"],
        }
    doc, data, detected = await _load_document(deps, state["document_id"])
    ocr_input = get_page_ocr_input(data, detected, page_no)
    await deps.emit(
        ev.STAGE_OCR,
        ev.STATUS_STARTED,
        f"OCR processing started for page {page_no}.",
        page_no=page_no,
    )
    obs = get_observability(deps.container)
    ocr_meta = {
        "document_id": state["document_id"],
        "exam_id": state.get("exam_id"),
        "workflow_id": deps.workflow_id,
        "page_no": page_no,
    }
    if obs is not None:
        with obs.span("ocr.page", metadata=ocr_meta):
            outcome = await deps.ocr.ocr_page(
                page_no=page_no,
                image_bytes=ocr_input[0] if ocr_input else None,
                mime_type=ocr_input[1] if ocr_input else "image/png",
                filename=doc.get("filename") or "page",
                sha256=doc.get("sha256") or "",
            )
    else:
        outcome = await deps.ocr.ocr_page(
            page_no=page_no,
            image_bytes=ocr_input[0] if ocr_input else None,
            mime_type=ocr_input[1] if ocr_input else "image/png",
            filename=doc.get("filename") or "page",
            sha256=doc.get("sha256") or "",
        )
    if obs is not None:
        # Sanitised: provider names, booleans, confidence and counts only - never page text.
        obs.trace_event(
            "ocr.page.completed",
            metadata={
                **ocr_meta,
                "resolved": outcome.resolved,
                "fallback_used": outcome.fallback_used,
                "provider": outcome.provider,
                "confidence": outcome.confidence,
                "attempts": len(outcome.attempts),
            },
        )
    now = deps.clock.now()
    threshold = float(getattr(settings, "ocr_uncertainty_review_threshold", 0.55) or 0.55)
    pages = artifact["pages"]
    page = next((p for p in pages if int(p["page_no"]) == page_no), None)
    reasons = list(state.get("needs_review_reasons") or [])
    if page is not None:
        if outcome.resolved:
            page["text"] = outcome.text
            page["ocr_status"] = "fallback" if outcome.fallback_used else "resolved"
            page["ocr_provider"] = outcome.provider
            page["confidence"] = outcome.confidence
            low_conf = outcome.confidence is not None and float(outcome.confidence) < threshold
            page["needs_review"] = bool(low_conf)
            page["reason"] = "ocr_fallback_used" if outcome.fallback_used else "ocr_resolved"
            if low_conf:
                page["reason"] = "ocr_low_confidence"
                reasons.append(f"page {page_no}: OCR confidence below review threshold")
        else:
            page["ocr_status"] = "unresolved"
            page["ocr_provider"] = None
            page["needs_review"] = True
            page["reason"] = outcome.unresolved_reason or "ocr_unresolved"
            reasons.append(f"page {page_no}: OCR unresolved ({page['reason']})")
    artifact["text"] = "\n\n".join(p["text"] for p in pages if p["text"]).strip()
    artifact["unresolved_pages"] = sorted(int(p["page_no"]) for p in pages if p.get("needs_ocr") and p.get("ocr_status") == "unresolved")
    artifact["fallback_pages"] = sorted(int(p["page_no"]) for p in pages if p.get("ocr_status") == "fallback")
    attempted_providers = list(state.get("attempted_ocr_providers") or [])
    provider_attempts = dict(state.get("ocr_provider_attempts") or {})
    provider_retries = dict(state.get("ocr_provider_retries") or {})
    ocr_errors = list(state.get("ocr_errors") or [])
    for att in outcome.attempts:
        if att.provider not in attempted_providers:
            attempted_providers.append(att.provider)
        provider_attempts[att.provider] = provider_attempts.get(att.provider, 0) + 1
        if att.retries:
            provider_retries[att.provider] = provider_retries.get(att.provider, 0) + int(att.retries)
        if att.status == "failed":
            artifact["warnings"].append(f"page {page_no}: OCR provider {att.provider} failed ({att.error or 'error'})")
            ocr_errors.append(
                {
                    "page_no": page_no,
                    "provider": att.provider,
                    "error": att.error or "error",
                    "fallback_reason": att.fallback_reason or att.error,
                }
            )
    successful_pages = sorted(
        {
            *(int(p) for p in (state.get("ocr_successful_pages") or [])),
            *([page_no] if outcome.resolved else []),
        }
    )
    failed_pages = sorted(
        {
            *(int(p) for p in (state.get("ocr_failed_pages") or []) if int(p) != page_no or not outcome.resolved),
            *([page_no] if not outcome.resolved else []),
        }
    )
    await deps.artifacts.save(
        artifact_id,
        kind="document_extraction",
        data=artifact,
        org_id=doc.get("org_id"),
        exam_id=doc.get("exam_id"),
        workflow_id=deps.workflow_id,
        created_at=now,
    )
    pages_done = pages_done_existing
    pages_done[str(page_no)] = {
        "status": page.get("ocr_status") if page else "unknown",
        "provider": page.get("ocr_provider") if page else None,
        "confidence": page.get("confidence") if page else None,
        "fallback_reason": outcome.fallback_reason or None,
    }
    total = int(artifact.get("total_pages") or 0)
    resolved_count = sum(1 for p in pages if not p.get("needs_ocr") or p.get("ocr_status") in {"resolved", "fallback"})
    if outcome.resolved and outcome.fallback_used:
        await deps.emit(
            ev.STAGE_OCR_FALLBACK,
            ev.STATUS_FALLBACK,
            f"Primary OCR unavailable for page {page_no}; fallback provider {outcome.provider} succeeded.",
            completed=resolved_count,
            total=total,
            page_no=page_no,
            provider=outcome.provider,
            fallback=True,
            fallback_reason=outcome.fallback_reason or None,
            mode=outcome.mode,
        )
    elif outcome.resolved:
        await deps.emit(
            ev.STAGE_OCR,
            ev.STATUS_COMPLETED,
            f"OCR quality validation passed for page {page_no}.",
            completed=resolved_count,
            total=total,
            page_no=page_no,
            provider=outcome.provider,
            mode=outcome.mode,
        )
    else:
        await deps.emit(
            ev.STAGE_OCR,
            ev.STATUS_NEEDS_REVIEW,
            f"OCR could not read page {page_no}; flagged for teacher review (not treated as a wrong answer).",
            completed=resolved_count,
            total=total,
            page_no=page_no,
            mode=outcome.mode,
        )
    return {
        "ocr_pending_pages": remaining,
        "pages_done": pages_done,
        "needs_review_reasons": reasons,
        "current_ocr_provider": outcome.provider or "",
        "attempted_ocr_providers": attempted_providers,
        "ocr_provider_attempts": provider_attempts,
        "ocr_provider_retries": provider_retries,
        "ocr_successful_pages": successful_pages,
        "ocr_failed_pages": failed_pages,
        "ocr_fallback_reason": outcome.fallback_reason or state.get("ocr_fallback_reason", ""),
        "ocr_errors": ocr_errors,
        "ocr_input_tokens": int(state.get("ocr_input_tokens") or 0) + int(outcome.input_tokens or 0),
        "ocr_output_tokens": int(state.get("ocr_output_tokens") or 0) + int(outcome.output_tokens or 0),
        "ocr_credits_used": round(float(state.get("ocr_credits_used") or 0.0) + float(outcome.credits_used or 0.0), 8),
        "ocr_estimated_cost_usd": round(
            float(state.get("ocr_estimated_cost_usd") or 0.0) + float(outcome.estimated_cost_usd or 0.0), 8
        ),
        "ocr_latency_ms": int(state.get("ocr_latency_ms") or 0) + int(outcome.latency_ms or 0),
        "ocr_final_provider": outcome.provider or state.get("ocr_final_provider", ""),
        "extraction_summary": {
            **(state.get("extraction_summary") or {}),
            "ocr_required_pages": int((state.get("extraction_summary") or {}).get("ocr_required_pages", 0)),
            "unresolved_pages": artifact["unresolved_pages"],
            "credits_used": round(float(state.get("ocr_credits_used") or 0.0) + float(outcome.credits_used or 0.0), 8),
        },
        "completed_actions": [*state.get("completed_actions", []), f"ocr_page:{page_no}"],
    }


async def finalize_document(state: AssessmentState) -> dict[str, Any]:
    deps = get_graph_deps()
    artifact_id = state["extraction_artifact_id"]
    artifact = await deps.artifacts.get(artifact_id)
    if artifact is None:
        raise ValidationAppError("Extraction artifact missing at finalisation.")
    problems = validate_extraction_artifact(artifact)
    if problems:
        artifact.setdefault("warnings", []).extend(problems)
        await deps.artifacts.save(
            artifact_id,
            kind="document_extraction",
            data=artifact,
            org_id=artifact.get("org_id"),
            exam_id=artifact.get("exam_id"),
            workflow_id=deps.workflow_id,
            created_at=deps.clock.now(),
        )
    pages = artifact["pages"]
    unresolved = artifact.get("unresolved_pages") or []
    fallback_pages = artifact.get("fallback_pages") or []
    reasons = list(state.get("needs_review_reasons") or [])
    for p in pages:
        if p.get("needs_ocr") and p.get("ocr_status") == "unresolved":
            msg = f"page {p['page_no']}: OCR unresolved; content flagged for review"
            if msg not in reasons and not any(f"page {p['page_no']}: OCR unresolved" in r for r in reasons):
                reasons.append(msg)
    needs_review = bool(unresolved) or any("confidence below" in r for r in reasons)
    summary = {
        "artifact_id": artifact_id,
        "document_id": artifact.get("document_id"),
        "filename": artifact.get("filename"),
        "sha256": artifact.get("sha256"),
        "total_pages": artifact.get("total_pages", len(pages)),
        "native_pages": sum(1 for p in pages if not p.get("needs_ocr")),
        "ocr_pages": sum(1 for p in pages if p.get("needs_ocr")),
        "fallback_pages": fallback_pages,
        "unresolved_pages": unresolved,
        "needs_review": needs_review,
        "text_chars": len(artifact.get("text") or ""),
        "mode": artifact.get("mode"),
        "warnings": (artifact.get("warnings") or [])[:20],
    }
    status = ev.STATUS_COMPLETED_WITH_WARNINGS if reasons else ev.STATUS_COMPLETED
    await deps.emit(
        ev.STAGE_EXTRACTION,
        status,
        f"Extraction finished: {summary['total_pages']} page(s), {len(unresolved)} unresolved, {len(fallback_pages)} via fallback OCR.",
        completed=summary["total_pages"],
        total=summary["total_pages"],
        pages_total=summary["total_pages"],
        pages_resolved=summary["total_pages"] - len(unresolved),
        fallback=bool(fallback_pages),
        mode=summary["mode"],
    )
    return {
        "extraction_summary": summary,
        "needs_review_reasons": reasons,
        "warnings": [*(state.get("warnings") or []), *(artifact.get("warnings") or [])[:10]],
        "completed_actions": [*state.get("completed_actions", []), f"finalize_document:{artifact.get('document_id')}"],
    }
