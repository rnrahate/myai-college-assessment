"""Knowledge indexing contract (regression for the Session F `mode` key bug).

The graph node reads `result["mode"]`; the success path used to return only
`embedding_mode`, raising `KeyError: 'mode'` during teacher preparation.
"""

from __future__ import annotations

from typing import Any

from ai_engine.deps import GraphDeps
from ai_engine.rag.indexing import build_exam_knowledge_index

QUESTIONS = [
    {
        "q_no": "1",
        "text": "State Newton's second law of motion.",
        "reference_answer": "F = m a, net force equals mass times acceleration.",
        "max_marks": 4.0,
        "question_type": "short_theory",
    },
    {
        "q_no": "2",
        "text": "A body of mass 5 kg is acted on by 20 N. Find the acceleration.",
        "reference_answer": "a = F / m = 20 / 5 = 4 m/s^2.",
        "max_marks": 6.0,
        "question_type": "numerical",
    },
]

EXAM = {
    "id": "exam_index_test",
    "org_id": "org_index_test",
    "subject_id": "sub_index_test",
}


async def _index(container: Any, questions: list[dict[str, Any]], version: int) -> dict[str, Any]:
    deps = GraphDeps(container=container, exam_id=EXAM["id"], org_id=EXAM["org_id"])
    return await build_exam_knowledge_index(deps, exam=EXAM, questions=questions, version=version)


async def test_success_path_returns_canonical_mode_key(container: Any) -> None:
    result = await _index(container, QUESTIONS, version=1)
    assert result["mode"] == "offline_fixture"
    assert result["embedding_mode"] == result["mode"]
    assert result["chunks"] >= 1
    assert result["dimension"] == 384
    assert result["warnings"] == []


async def test_empty_path_returns_canonical_mode_key(container: Any) -> None:
    result = await _index(container, [], version=1)
    assert result["mode"] == "offline_fixture"
    assert result["chunks"] == 0
    assert result["warnings"]


async def test_indexed_chunks_carry_atlas_filter_fields(container: Any) -> None:
    await _index(container, QUESTIONS, version=2)
    chunks = await container.knowledge.list_for_exam(EXAM["id"], version=2)
    assert chunks
    chunk = chunks[0]
    for field in ("organization_id", "subject_id", "exam_id", "question_no", "knowledge_version", "approved"):
        assert field in chunk, f"Atlas Vector Search filter field '{field}' missing"
    assert len(chunk["embedding"]) == 384


async def test_reindex_is_idempotent(container: Any) -> None:
    first = await _index(container, QUESTIONS, version=3)
    second = await _index(container, QUESTIONS, version=3)
    assert first["chunks"] == second["chunks"]
    stored = await container.knowledge.list_for_exam(EXAM["id"], version=3)
    assert len(stored) == second["chunks"]
