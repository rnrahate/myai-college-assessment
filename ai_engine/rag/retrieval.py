"""Scoped evidence retrieval: direct exam/question lookup -> Atlas/local vector -> conditional Tavily."""

from __future__ import annotations

from typing import Any

from ai_engine.tools.direct_retrieval import direct_question_lookup, join_chunks_text
from ai_engine.tools.tavily_search import TavilyClient
from ai_engine.tools.vector_search import semantic_search

_INSUFFICIENT_KEY_CHARS = 40


async def retrieve_question_evidence(
    deps: Any,
    *,
    exam: dict[str, Any],
    q_no: str,
    knowledge_version: int,
    question_type: str = "short_theory",
    question_text: str = "",
    allow_external: bool = True,
    top_k: int = 3,
) -> dict[str, Any]:
    """Retrieve approved evidence for one question within the frozen exam scope only."""
    container = deps.container
    warnings: list[str] = []
    evidence: list[dict[str, Any]] = []
    direct = await direct_question_lookup(
        container.knowledge,
        exam_id=exam["id"],
        knowledge_version=knowledge_version,
        q_no=q_no,
        approved_only=True,
    )
    direct_text = join_chunks_text(direct, max_chars=4000)
    for c in direct:
        evidence.append(
            {
                "retrieval": "direct",
                "q_no": c.get("q_no"),
                "text": c.get("text"),
                "source_kind": c.get("source_kind", "answer_key"),
                "source_refs": c.get("source_refs") or [],
                "chunk_index": c.get("chunk_index"),
            }
        )

    vector_method: str | None = None
    insufficient = len(direct_text.strip()) < _INSUFFICIENT_KEY_CHARS
    if insufficient:
        query = f"{question_text} {q_no}".strip() or f"question {q_no}"
        try:
            vres = await semantic_search(
                container.db,
                container.settings,
                deps.embeddings,
                query=query,
                org_id=exam["org_id"],
                exam_id=exam["id"],
                subject_id=exam.get("subject_id"),
                knowledge_version=knowledge_version,
                q_no=None,
                top_k=top_k,
            )
            vector_method = vres["method"]
            warnings.extend(vres.get("warnings") or [])
            existing_texts = {e["text"] for e in evidence}
            for r in vres["results"]:
                if r.get("text") and r["text"] not in existing_texts:
                    evidence.append({"retrieval": "vector", **r})
        except Exception as exc:  # retrieval failure -> review, never fabricated evidence
            warnings.append(f"vector_retrieval_failed:{type(exc).__name__}")
            vector_method = "failed"

    tavily_info: dict[str, Any] = {"used": False, "citations": [], "mode": None}
    tavily_enabled = bool(exam.get("tavily_enabled")) and allow_external
    if tavily_enabled and insufficient:
        try:
            client = TavilyClient(container.settings, cache_repo=container.tavily_cache)
            tres = await client.search(
                f"{question_text} official reference answer",
                exam_id=exam["id"],
                org_id=exam["org_id"],
                job_id=deps.job_id,
            )
            tavily_info = {
                "used": bool(tres.get("used")),
                "mode": tres.get("mode"),
                "cached": tres.get("cached", False),
                "query": tres.get("query"),
                "citations": [
                    {
                        "title": r.get("title", "")[:200],
                        "url": r.get("url", "")[:300],
                        "snippet": r.get("content", "")[:600],
                        "authoritative": r.get("authoritative", False),
                    }
                    for r in tres.get("results", [])
                ],
                "retrieved_at": tres.get("retrieved_at"),
                "warning": tres.get("warning", ""),
            }
            if tres.get("warning"):
                warnings.append(str(tres["warning"]))
        except Exception as exc:
            warnings.append(f"tavily_failed:{getattr(exc, 'code', type(exc).__name__)}")
            tavily_info = {"used": False, "citations": [], "error": getattr(exc, "code", type(exc).__name__)}

    return {
        "q_no": q_no,
        "direct_found": bool(direct),
        "direct_text": direct_text,
        "evidence": evidence,
        "vector_method": vector_method,
        "tavily": tavily_info,
        "warnings": warnings,
        "sufficient_key_content": not insufficient,
    }
