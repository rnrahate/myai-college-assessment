"""Build and version the approved exam knowledge index (question-aware chunks + CPU embeddings)."""

from __future__ import annotations

from typing import Any

from ai_engine.rag.chunking import chunk_question_knowledge
from ai_engine.tools.embeddings import EXPECTED_DIM, validate_vector


async def build_exam_knowledge_index(
    deps: Any,
    *,
    exam: dict[str, Any],
    questions: list[dict[str, Any]],
    version: int,
) -> dict[str, Any]:
    """Idempotently rebuild knowledge chunks for (exam_id, knowledge_version)."""
    container = deps.container
    exam_id = exam["id"]
    org_id = exam["org_id"]
    # Idempotency: remove any partially written chunks for this version before re-indexing.
    await container.knowledge.delete_version(exam_id, version)
    chunks = chunk_question_knowledge(questions)
    if not chunks:
        return {"knowledge_version": version, "chunks": 0, "embedding_model": deps.embeddings.model_label, "mode": deps.embeddings.mode, "warnings": ["no question content available for indexing"]}
    texts = [c["text"] for c in chunks]
    vectors = await deps.embeddings.embed_documents(texts)
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding backend returned an unexpected number of vectors.")
    now = deps.clock.now()
    docs: list[dict[str, Any]] = []
    for chunk, vec in zip(chunks, vectors, strict=True):
        problems = validate_vector(vec, EXPECTED_DIM)
        if problems:
            raise RuntimeError(f"Invalid embedding vector: {problems}")
        docs.append(
            {
                **chunk,
                "org_id": org_id,
                # Canonical filter field names required by the Atlas Vector Search index (spec §8).
                "organization_id": org_id,
                "question_no": chunk.get("q_no"),
                "subject_id": exam.get("subject_id"),
                "exam_id": exam_id,
                "question_id": chunk.get("question_id"),
                "knowledge_version": version,
                "approved": False,
                "embedding": vec,
                "embedding_dim": EXPECTED_DIM,
                "embedding_model": deps.embeddings.model_label,
                "embedding_mode": deps.embeddings.mode,
                "created_at": now,
            }
        )
    inserted = await container.knowledge.insert_chunks(docs)
    return {
        "knowledge_version": version,
        "chunks": len(inserted),
        "embedding_model": deps.embeddings.model_label,
        "embedding_mode": deps.embeddings.mode,
        # `mode` is the canonical key consumed by the graph node (kept identical to the
        # empty-result path above so both branches share one contract).
        "mode": deps.embeddings.mode,
        "dimension": EXPECTED_DIM,
        "warnings": [],
    }
