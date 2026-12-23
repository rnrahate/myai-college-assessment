"""Question-aware knowledge chunking for the approved exam knowledge base."""

from __future__ import annotations

import re
from typing import Any

DEFAULT_MAX_TOKENS = 180
DEFAULT_OVERLAP_TOKENS = 30


def approx_tokens(text: str) -> int:
    """Whitespace/punctuation approximation (~4 chars per token) used for chunk sizing."""
    return max(1, len(text) // 4) if text else 0


def _split_answer(answer: str, budget: int) -> list[str]:
    if approx_tokens(answer) <= budget:
        return [answer]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", answer) if s.strip()]
    if not sentences:
        sentences = [answer]
    # Greedy sentences into chunks of <= budget tokens.
    chunks: list[str] = []
    current: list[str] = []
    cur_tokens = 0
    for s in sentences:
        st = approx_tokens(s)
        if current and cur_tokens + st > budget:
            chunks.append(" ".join(current))
            current = [s]
            cur_tokens = st
        else:
            current.append(s)
            cur_tokens += st
    if current:
        chunks.append(" ".join(current))
    # Hard-split any oversized single sentence.
    out: list[str] = []
    for c in chunks:
        if approx_tokens(c) <= budget:
            out.append(c)
            continue
        words = c.split()
        step = max(1, budget * 3)
        for i in range(0, len(words), step):
            out.append(" ".join(words[i : i + step]))
    return out


def chunk_question_knowledge(
    questions: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """Create chunks aligned to question IDs from the official question paper + answer key.

    `questions` items need q_no, text, answer_text, accepted_answers, optional, source_refs,
    question_type, page_refs (optional).
    """
    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    for q in questions:
        q_no = str(q["q_no"])
        q_text = str(q.get("text") or "").strip()
        answer = str(q.get("answer_text") or "").strip()
        alternatives = [str(a) for a in (q.get("accepted_answers") or []) if str(a).strip()]
        header = f"Question {q_no} ({q.get('question_type', 'short_theory')}, {q.get('max_marks', 1)} marks): {q_text}"
        if not answer and not alternatives:
            body_parts = ["Official reference answer: not supplied in the official answer key."]
        else:
            body_parts = [f"Official reference answer: {answer}"]
            if alternatives:
                body_parts.append("Accepted alternatives: " + "; ".join(alternatives))
        body = "\n".join(body_parts)
        budget = max(60, max_tokens - approx_tokens(header))
        pieces = _split_answer(body, budget)
        for piece_no, piece in enumerate(pieces):
            if piece_no > 0 and overlap_tokens > 0:
                prev_words = pieces[piece_no - 1].split()
                overlap = " ".join(prev_words[-overlap_tokens:]) if prev_words else ""
                piece_text = (overlap + " " + piece).strip() if overlap else piece
            else:
                piece_text = piece
            text = f"{header}\n{piece_text}".strip()
            chunks.append(
                {
                    "q_no": q_no,
                    "question_id": q.get("question_id") or q.get("id"),
                    "chunk_index": chunk_index,
                    "piece_index": piece_no,
                    "text": text,
                    "token_count": approx_tokens(text),
                    "source_kind": "answer_key" if answer else "question_paper",
                    "source_refs": list(q.get("source_refs") or [])[:10],
                    "question_type": q.get("question_type", "short_theory"),
                    "optional": bool(q.get("optional", False)),
                }
            )
            chunk_index += 1
    return chunks
