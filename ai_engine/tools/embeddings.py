"""Embedding backends (CPU only).

Live mode uses the approved BAAI/bge-small-en-v1.5 sentence-transformers model
(384-dimensional, normalised, query instruction prefix). Offline fixture mode uses a
deterministic hashed-lexical 384-d embedder so graph/index code paths run without
downloading model weights; every stored chunk records which backend produced it
(`embedding_model`, `embedding_mode`) and dimensions are always validated as 384.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
from typing import Any, Protocol

from app.core.exceptions import ServiceUnavailableError

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EXPECTED_DIM = 384


class EmbeddingBackend(Protocol):
    model_label: str
    mode: str
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    out = [w for w in words if len(w) > 1]
    out.extend(f"{a}_{b}" for a, b in itertools.pairwise(words) if len(a) > 1 or len(b) > 1)
    return out


class OfflineHashEmbeddings:
    """Deterministic hashed bag-of-words/bigrams (NOT the real BGE model)."""

    model_label = "offline-fixture-hash-384"
    mode = "offline_fixture"
    dim = EXPECTED_DIM

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        if not toks:
            return vec
        for tok in toks:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class BGEEmbeddings:
    """BAAI/bge-small-en-v1.5 on CPU (lazy import; optional `embeddings` extra)."""

    mode = "live"
    dim = EXPECTED_DIM

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "cpu") -> None:
        self.model_label = model_name
        self.device = device
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise ServiceUnavailableError(
                "sentence-transformers is not installed. Run: uv sync --locked --extra embeddings",
                details={"model": model_name},
            ) from exc
        try:
            self._model: Any = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Embedding model '{model_name}' could not be loaded on CPU. Check the local model cache/network.",
                details={"model": model_name},
            ) from exc
        # sentence-transformers renamed the accessor; the old name emits a
        # FutureWarning on new versions and is the only one on old versions.
        getter = getattr(self._model, "get_embedding_dimension", None)
        dim = int(getter() if getter is not None else self._model.get_sentence_embedding_dimension())
        if dim != EXPECTED_DIM:
            raise ServiceUnavailableError(
                f"Embedding model returned dimension {dim}, expected {EXPECTED_DIM}. Refusing mixed-dimension index.",
                details={"dimension": dim},
            )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            out.extend(await asyncio.to_thread(self._encode, batch))
        return out

    async def embed_query(self, text: str) -> list[float]:
        vecs = await asyncio.to_thread(self._encode, [BGE_QUERY_INSTRUCTION + text])
        return vecs[0]


def build_embedding_backend(settings: Any) -> EmbeddingBackend:
    if settings.ai_mode == "offline_fixture":
        return OfflineHashEmbeddings()
    return BGEEmbeddings(model_name=settings.embedding_model, device=settings.embedding_device)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def validate_vector(vec: list[float], expected_dim: int = EXPECTED_DIM) -> list[str]:
    problems: list[str] = []
    if len(vec) != expected_dim:
        problems.append(f"vector dimension {len(vec)} != {expected_dim}")
    if any(not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in vec):
        problems.append("vector contains non-finite values")
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 0:
        problems.append("vector has zero norm")
    return problems
