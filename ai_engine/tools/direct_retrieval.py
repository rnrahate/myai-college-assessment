"""Direct exam/question-ID knowledge lookup (always attempted before vector search)."""

from __future__ import annotations

from typing import Any


async def direct_question_lookup(
    knowledge_repo: Any,
    *,
    exam_id: str,
    knowledge_version: int,
    q_no: str,
    approved_only: bool = True,
) -> list[dict[str, Any]]:
    """Return approved knowledge chunks for a question, ordered by chunk index."""
    if not knowledge_version:
        return []
    chunks = await knowledge_repo.list_for_exam(exam_id, version=knowledge_version, question_no=q_no)
    if approved_only:
        chunks = [c for c in chunks if c.get("approved") is True]
    return sorted(chunks, key=lambda c: (int(c.get("chunk_index", 0)), int(c.get("piece_index", 0))))


def join_chunks_text(chunks: list[dict[str, Any]], *, max_chars: int = 6000) -> str:
    parts: list[str] = []
    size = 0
    for c in chunks:
        t = str(c.get("text") or "").strip()
        if not t:
            continue
        if size + len(t) > max_chars:
            parts.append(t[: max(0, max_chars - size)])
            break
        parts.append(t)
        size += len(t) + 2
    return "\n\n".join(parts)
