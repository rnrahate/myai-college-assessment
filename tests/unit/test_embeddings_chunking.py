"""Offline embeddings (deterministic 384-d) and question-aware chunking."""

from __future__ import annotations

import math

import pytest

from ai_engine.rag.chunking import chunk_question_knowledge
from ai_engine.tools.embeddings import (
    EXPECTED_DIM,
    OfflineHashEmbeddings,
    build_embedding_backend,
    cosine_similarity,
    validate_vector,
)


@pytest.fixture
def backend() -> OfflineHashEmbeddings:
    return OfflineHashEmbeddings()


async def test_offline_embeddings_are_deterministic_and_sized(backend: OfflineHashEmbeddings) -> None:
    a1 = await backend.embed_documents(["Newton's second law"])
    a2 = await backend.embed_documents(["Newton's second law"])
    assert a1 == a2
    assert len(a1[0]) == EXPECTED_DIM
    assert validate_vector(a1[0], EXPECTED_DIM) == []


async def test_offline_embeddings_differ_per_text(backend: OfflineHashEmbeddings) -> None:
    vecs = await backend.embed_documents(["photosynthesis in plants", "kernel panic debugging"])
    assert vecs[0] != vecs[1]


async def test_similar_texts_score_higher_than_unrelated(backend: OfflineHashEmbeddings) -> None:
    query = await backend.embed_query("newtons second law of motion")
    related = await backend.embed_query("newton second law force mass acceleration")
    unrelated = await backend.embed_query("cooking pasta recipes")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)
    assert cosine_similarity(query, unrelated) == 0.0


async def test_vectors_are_unit_norm(backend: OfflineHashEmbeddings) -> None:
    vec = (await backend.embed_documents(["energy is conserved"]))[0]
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-6


def test_build_embedding_backend_offline_mode(settings) -> None:
    backend = build_embedding_backend(settings)
    assert isinstance(backend, OfflineHashEmbeddings)
    assert backend.mode == "offline_fixture"
    assert backend.dim == EXPECTED_DIM


def test_chunk_question_knowledge_aligns_to_questions() -> None:
    questions = [
        {"q_no": "1", "text": "State Newton's second law.", "reference_answer": "F = m a.", "max_marks": 4.0},
        {"q_no": "2", "text": "Find the acceleration.", "reference_answer": "a = F / m = 4 m/s^2.", "max_marks": 6.0},
    ]
    chunks = chunk_question_knowledge(questions)
    assert chunks, "expected at least one chunk"
    assert all("q_no" in c for c in chunks)
    assert {c["q_no"] for c in chunks} <= {"1", "2"}


def test_chunk_question_knowledge_empty_input() -> None:
    assert chunk_question_knowledge([]) == []
