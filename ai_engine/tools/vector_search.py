"""Atlas Vector Search (production) with a strictly-scoped local cosine fallback.

All queries prefilter by organization, exam, approved flag and knowledge version
(and subject where provided). Cosine similarity never assigns marks; it only
returns approved evidence text for rubric scoring.
"""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)


def _scope_filter(*, org_id: str, exam_id: str, subject_id: str | None, knowledge_version: int, q_no: str | None = None) -> dict[str, Any]:
    filt: dict[str, Any] = {
        "organization_id": org_id,
        "exam_id": exam_id,
        "knowledge_version": int(knowledge_version),
        "approved": True,
    }
    if subject_id:
        filt["subject_id"] = subject_id
    if q_no:
        filt["question_no"] = q_no
    return filt


async def semantic_search(
    db: Any,
    settings: Any,
    backend: Any,
    *,
    query: str,
    org_id: str,
    exam_id: str,
    subject_id: str | None,
    knowledge_version: int,
    q_no: str | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Return {results: [{text, q_no, source_kind, source_refs, score}], method, warnings}."""
    warnings: list[str] = []
    collection_name = settings.vector_collection
    filt = _scope_filter(org_id=org_id, exam_id=exam_id, subject_id=subject_id, knowledge_version=knowledge_version, q_no=q_no)
    if settings.atlas_vector_search_enabled:
        try:
            query_vec = await backend.embed_query(query)
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": settings.vector_index_name,
                        "path": "embedding",
                        "queryVector": query_vec,
                        "numCandidates": max(50, top_k * 15),
                        "limit": top_k,
                        "filter": filt,
                    }
                },
                {
                    "$project": {
                        "_id": 0,
                        "q_no": 1,
                        "text": 1,
                        "source_kind": 1,
                        "source_refs": 1,
                        "chunk_index": 1,
                        "score": {"$meta": "vectorSearchScore"},
                    }
                },
            ]
            docs = await db[collection_name].aggregate(pipeline).to_list(length=top_k)
            return {"results": docs, "method": "atlas_vector_search", "warnings": warnings}
        except Exception as exc:
            warnings.append(f"Atlas vector search unavailable ({type(exc).__name__}); used scoped local cosine fallback.")
            logger.warning("atlas_vector_search_failed", exc_type=type(exc).__name__)

    # Local fallback: deterministic, same scope filter, in-DB approved chunks only.
    query_vec = await backend.embed_query(query)
    candidates = await db[collection_name].find(filt).limit(2000).to_list(length=2000)
    import numpy as np

    q = np.asarray(query_vec, dtype="float32")
    scored: list[tuple[float, dict[str, Any]]] = []
    for c in candidates:
        emb = c.get("embedding")
        if not isinstance(emb, list) or len(emb) != len(query_vec):
            continue  # never mix dimensions/backends
        if c.get("embedding_model") and c.get("embedding_model") != getattr(backend, "model_label", None):
            continue
        v = np.asarray(emb, dtype="float32")
        denom = float(np.linalg.norm(q) * np.linalg.norm(v))
        if denom <= 0:
            continue
        sim = float(np.dot(q, v) / denom)
        scored.append((sim, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [
        {
            "q_no": c.get("q_no"),
            "text": c.get("text"),
            "source_kind": c.get("source_kind"),
            "source_refs": c.get("source_refs") or [],
            "chunk_index": c.get("chunk_index"),
            "score": round(sim, 6),
        }
        for sim, c in scored[:top_k]
    ]
    return {
        "results": results,
        "method": "atlas_failed_local_fallback" if settings.atlas_vector_search_enabled else "local_cosine_fallback",
        "warnings": warnings,
    }
