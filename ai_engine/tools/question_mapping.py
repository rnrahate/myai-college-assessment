"""Deterministic question-paper / answer-key parsing and answer mapping.

Python rules run first (§14). LLM formatting/mapping is only used when the
deterministic parser reports low confidence and a live provider is approved.
Source text is preserved verbatim for student answers (no silent correction).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

Q_START_RE = re.compile(r"^\s*(?:Q(?:uestion)?\.?\s*)?(\d{1,3})\s*[\.\)\:\-]\s*(.*)$", re.IGNORECASE)
SUB_START_RE = re.compile(r"^\s*\(?([a-d])\)\s*(.*)$", re.IGNORECASE)
MARKS_RE = re.compile(r"[\(\[]?\s*(\d+(?:\.\d+)?)\s*(?:marks?|pts?|points?)\s*[\)\]]?", re.IGNORECASE)
OPTIONAL_RE = re.compile(r"\b(optional|any\s+one|attempt\s+any|choose\s+any)\b", re.IGNORECASE)
OR_LINE_RE = re.compile(r"^\s*(?:or|/)\s*$", re.IGNORECASE)
MCQ_OPTION_RE = re.compile(r"(?:^|\s)\(?([A-Da-d])\)?[\.\)]\s+\S")


@dataclass
class ParsedQuestion:
    q_no: str
    text: str
    max_marks: float | None
    question_type: str
    optional: bool = False
    optional_group: str | None = None
    source_lines: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "q_no": self.q_no,
            "parent_q_no": None,
            "text": self.text,
            "max_marks": self.max_marks if self.max_marks is not None else 1.0,
            "marks_detected": self.max_marks is not None,
            "question_type": self.question_type,
            "optional": self.optional,
            "optional_group": self.optional_group,
            "source_refs": [{"line": ln} for ln in self.source_lines],
        }


def infer_question_type(text: str, marks: float | None = None) -> str:
    t = text.lower()
    if re.search(r"\btrue\s+or\s+false\b|\btrue/false\b", t):
        return "true_false"
    if re.search(r"fill\s+in\s+the\s+blank|_{3,}", t):
        return "fill_blank"
    if len(MCQ_OPTION_RE.findall(text)) >= 2 and re.search(r"choose|correct\s+option|mcq|which\s+of", t):
        return "mcq"
    if len(MCQ_OPTION_RE.findall(text)) >= 3:
        return "mcq"
    if re.search(r"\b(prove|derive|show\s+that|hence\s+show)\b", t):
        return "derivation"
    if re.search(r"\b(draw|diagram|graph|chart|plot|label)\b", t):
        return "diagram"
    if re.search(r"\b(calculate|compute|evaluate|solve|find\s+the\s+value|simplify)\b", t):
        return "numerical"
    if marks is not None and marks >= 8:
        return "long_theory"
    return "short_theory"


def parse_questions_from_text(text: str, *, default_group_optional: bool = True) -> tuple[list[ParsedQuestion], list[str]]:
    """Parse numbered questions from extracted document text.

    Returns (questions, warnings). Missing marks are flagged, never invented.
    Consecutive questions separated by an 'OR' line are placed in one optional group.
    """
    warnings: list[str] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, list[str], list[int]]] = []
    current_no: str | None = None
    current_lines: list[str] = []
    current_src: list[int] = []
    or_positions: set[int] = set()  # index into blocks where an OR preceded the question

    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            if current_no is not None:
                current_lines.append("")
            continue
        if OR_LINE_RE.match(line) and current_no is not None:
            blocks.append((current_no, current_lines, current_src))
            current_no = None
            current_lines = []
            current_src = []
            or_positions.add(len(blocks))
            continue
        m = Q_START_RE.match(line)
        if m:
            # a numeric line like "2.5 kg" inside an answer shouldn't start a question: require capital/word or marks.
            rest = m.group(2).strip()
            looks_like_question = bool(rest) and (rest[0].isalpha() or rest[0] in "([$")
            if looks_like_question:
                if current_no is not None:
                    blocks.append((current_no, current_lines, current_src))
                current_no = m.group(1)
                current_lines = [line]
                current_src = [i + 1]
                continue
        if current_no is not None:
            current_lines.append(line)
            current_src.append(i + 1)

    if current_no is not None:
        blocks.append((current_no, current_lines, current_src))

    questions: list[ParsedQuestion] = []
    seen_numbers: set[str] = set()
    prev_group: str | None = None
    prev_block_index = -1
    for idx, (q_no, blines, src) in enumerate(blocks):
        body = "\n".join(line for line in blines if line).strip()
        marks_match = MARKS_RE.search(body)
        marks = float(marks_match.group(1)) if marks_match else None
        if marks is None:
            warnings.append(f"question {q_no}: marks not detected")
        if marks is not None and marks <= 0:
            warnings.append(f"question {q_no}: non-positive marks detected")
        if q_no in seen_numbers:
            warnings.append(f"question {q_no}: duplicate question number detected")
        seen_numbers.add(q_no)
        qtype = infer_question_type(body, marks)
        optional = bool(OPTIONAL_RE.search(body)) and default_group_optional
        group: str | None = None
        if idx in or_positions:
            optional = True
            if prev_group is not None and prev_block_index == idx - 1:
                group = prev_group
            else:
                group = f"G{prev_block_index}-{idx}" if prev_block_index >= 0 else f"G{idx}"
            if questions and questions[-1].q_no == blocks[idx - 1][0] and prev_group is None and prev_block_index >= 0:
                questions[-1].optional = True
                questions[-1].optional_group = group
        elif optional:
            group = f"G{idx}"
        if group is not None:
            prev_group = group
        else:
            prev_group = None
        prev_block_index = idx
        questions.append(
            ParsedQuestion(
                q_no=q_no,
                text=body,
                max_marks=marks,
                question_type=qtype,
                optional=optional,
                optional_group=group,
                source_lines=src,
            )
        )

    if not questions:
        warnings.append("no numbered questions detected")
    return questions, warnings


def parse_answer_key_text(text: str) -> dict[str, str]:
    """Parse numbered reference answers from the official key text."""
    lines = text.replace("\r\n", "\n").split("\n")
    answers: dict[str, list[str]] = {}
    current: str | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = Q_START_RE.match(line)
        if m and m.group(2).strip():
            current = m.group(1)
            answers.setdefault(current, [])
            answers[current].append(m.group(2).strip())
        elif re.match(r"^(?:Ans(?:wer)?\.?\s*)(\d{1,3})\s*[\.\)\:\-]?\s*(.*)$", line, re.IGNORECASE):
            m2 = re.match(r"^(?:Ans(?:wer)?\.?\s*)(\d{1,3})\s*[\.\)\:\-]?\s*(.*)$", line, re.IGNORECASE)
            if m2:
                current = m2.group(1)
                answers.setdefault(current, [])
                answers[current].append(m2.group(2).strip())
        elif current is not None:
            answers[current].append(line)
    return {k: "\n".join(v).strip() for k, v in answers.items()}


def split_alternatives(answer_text: str) -> list[str]:
    """Derive accepted alternative answer strings from an official answer key line."""
    if not answer_text:
        return []
    cleaned = re.sub(r"^\s*(?:answer|ans)\s*[:\-]?\s*", "", answer_text.strip(), flags=re.IGNORECASE)
    # Split on OR / semicolons / pipes / slashes surrounded by spaces (do not split fractions like 1/2).
    parts = re.split(r"\s+(?:or|OR)\s+|\s*[;|]\s*|\s+/\s+", cleaned)
    alts = [p.strip(" .") for p in parts if p and p.strip(" .")]
    if cleaned.strip(" .") not in alts:
        alts.insert(0, cleaned.strip(" ."))
    out: list[str] = []
    for a in alts:
        if a and a not in out:
            out.append(a)
    return out[:8]


def map_answer_blocks_to_questions(text: str, questions: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Map student answer-sheet text blocks to question numbers using Python rules first.

    Returns ({q_no: {text, source_lines, matched}}, warnings). Unmatched text is reported.
    """
    warnings: list[str] = []
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    current: str | None = None
    current_lines: list[str] = []
    current_src: list[int] = []
    header_re = re.compile(r"^\s*(?:Q\.?\s*|Question\s*|Ans(?:wer)?\.?\s*)?(\d{1,3})\s*[\.\)\:\-]\s*(.*)$", re.IGNORECASE)

    def flush() -> None:
        nonlocal current, current_lines, current_src
        if current is not None:
            if current not in blocks:
                order.append(current)
                blocks[current] = {"text": "\n".join(ln for ln in current_lines if ln.strip()).strip(), "source_lines": list(current_src)}
            else:
                blocks[current]["text"] = (blocks[current]["text"] + "\n" + "\n".join(current_lines).strip()).strip()
                blocks[current]["source_lines"].extend(current_src)
        current = None
        current_lines = []
        current_src = []

    for i, raw in enumerate(lines):
        line = raw.strip()
        m = header_re.match(line)
        if m and (m.group(2).strip() or len(line) <= 8):
            # Treat as a new answer block header.
            flush()
            current = m.group(1)
            current_src = [i + 1]
            current_lines = [m.group(2).strip()] if m.group(2).strip() else []
            continue
        if current is not None:
            current_lines.append(raw.rstrip())
            current_src.append(i + 1)
    flush()

    valid_q = {str(q["q_no"]) for q in questions}
    mapped: dict[str, dict[str, Any]] = {}
    for q_no in order:
        if q_no in valid_q:
            mapped[q_no] = {
                "text": blocks[q_no]["text"],
                "source_lines": blocks[q_no]["source_lines"],
                "matched": True,
                "mapping_method": "deterministic_pattern",
            }
        else:
            warnings.append(f"unmatched answer block for unknown question {q_no}")
    for q in questions:
        q_no = str(q["q_no"])
        if q_no not in mapped:
            warnings.append(f"no answer block mapped for question {q_no}")
    return mapped, warnings
