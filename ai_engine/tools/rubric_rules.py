"""Deterministic rubric generation and rubric-level scoring helpers.

These functions underpin the offline fixture provider (explicitly labelled) and
provide Python-side validation/normalisation for live provider outputs. Live
Decision 2 / Groq adapters follow the same data contracts.
"""

from __future__ import annotations

import re
from typing import Any

from ai_engine.tools.mathematical_verification import verify_equivalence
from ai_engine.tools.question_mapping import split_alternatives

LEVELS_5: list[dict[str, Any]] = [
    {"level_id": "L0", "label": "Incorrect or missing", "description": "No relevant correct content; blank, off-topic, or fundamentally wrong.", "awarded_fraction": 0.0},
    {"level_id": "L1", "label": "Minimal", "description": "Only isolated relevant fragments; misses the main requirement.", "awarded_fraction": 0.25},
    {"level_id": "L2", "label": "Partially correct", "description": "Covers part of the required content but has significant gaps or errors.", "awarded_fraction": 0.5},
    {"level_id": "L3", "label": "Mostly correct", "description": "Covers nearly all required content with minor omissions or imprecision.", "awarded_fraction": 0.75},
    {"level_id": "L4", "label": "Complete and correct", "description": "Fully correct, complete and accurate against the official reference.", "awarded_fraction": 1.0},
]

LEVELS_3: list[dict[str, Any]] = [
    {"level_id": "L0", "label": "Incorrect or missing", "description": "No relevant correct content or fundamentally wrong.", "awarded_fraction": 0.0},
    {"level_id": "L1", "label": "Partially correct", "description": "Some correct elements with significant gaps or errors.", "awarded_fraction": 0.5},
    {"level_id": "L2", "label": "Complete and correct", "description": "Fully correct and complete against the official reference.", "awarded_fraction": 1.0},
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been",
    "with", "as", "by", "at", "from", "that", "this", "it", "its", "which", "what", "when", "where",
    "how", "why", "can", "could", "should", "would", "will", "shall", "may", "might", "must", "do", "does",
    "did", "has", "have", "had", "not", "no", "but", "if", "then", "than", "so", "such", "also", "into", "their",
    "there", "these", "those", "they", "them", "he", "she", "his", "her", "we", "you", "your", "our", "i",
    "answer", "question", "marks", "mark", "following", "given", "using", "use", "find", "show", "write",
    "explain", "describe", "state", "briefly", "correctly", "correct", "option", "choose",
}


def content_tokens(text: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    out: set[str] = set()
    for w in words:
        if len(w) <= 2 or w in STOPWORDS:
            continue
        # light stemming for common plural/verb forms
        stem = w
        if len(stem) > 4 and stem.endswith("ies"):
            stem = stem[:-3] + "y"
        elif len(stem) > 4 and stem.endswith("es") and not stem.endswith("ses"):
            stem = stem[:-2]
        elif len(stem) > 3 and stem.endswith("s") and not stem.endswith("ss"):
            stem = stem[:-1]
        out.add(stem)
    return out


def _round2(x: float) -> float:
    return round(x + 1e-9, 2)


def build_rubric_questions(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a deterministic proposed rubric for every question.

    Criteria always sum exactly to the official question max marks. Levels are
    ordered lowest (0 fraction) to highest (1.0) for Decision API `score` use.
    """
    rubric_questions: list[dict[str, Any]] = []
    for q in questions:
        q_no = str(q["q_no"])
        q_max = float(q["max_marks"])
        qtype = q.get("question_type") or "short_theory"
        ref = str(q.get("answer_text") or "")
        accepted = list(q.get("accepted_answers") or []) or split_alternatives(ref)
        if qtype in {"mcq", "true_false", "fill_blank"}:
            criteria = [
                {
                    "criterion_id": f"{q_no}_c1",
                    "description": "Matches an accepted official answer (alternative correct answers accepted).",
                    "max_marks": q_max,
                    "levels": LEVELS_3,
                }
            ]
        elif qtype in {"numerical", "derivation"}:
            c1 = _round2(q_max * 0.5)
            c2 = _round2(q_max - c1)
            criteria = [
                {
                    "criterion_id": f"{q_no}_c1",
                    "description": "Correct method, setup, and intermediate working steps.",
                    "max_marks": c1,
                    "levels": LEVELS_5,
                },
                {
                    "criterion_id": f"{q_no}_c2",
                    "description": "Final answer/result correct and consistent with the working.",
                    "max_marks": c2,
                    "levels": LEVELS_5,
                },
            ]
        elif qtype == "long_theory" or q_max >= 8:
            c1 = _round2(q_max * 0.6)
            c2 = _round2(q_max - c1)
            criteria = [
                {
                    "criterion_id": f"{q_no}_c1",
                    "description": "Factual accuracy and coverage of the required concepts from the reference answer.",
                    "max_marks": c1,
                    "levels": LEVELS_5,
                },
                {
                    "criterion_id": f"{q_no}_c2",
                    "description": "Logical structure, reasoning and clarity of explanation.",
                    "max_marks": c2,
                    "levels": LEVELS_5,
                },
            ]
        else:
            criteria = [
                {
                    "criterion_id": f"{q_no}_c1",
                    "description": "Correctness and completeness of the core content against the reference answer.",
                    "max_marks": q_max,
                    "levels": LEVELS_5,
                }
            ]
        rubric_questions.append(
            {
                "q_no": q_no,
                "max_marks": q_max,
                "question_type": qtype,
                "criteria": criteria,
                "reference_answer": ref,
                "accepted_alternatives": accepted,
                "source_refs": q.get("source_refs") or [],
                "optional": bool(q.get("optional", False)),
                "optional_group": q.get("optional_group"),
            }
        )
    return rubric_questions


def normalize_answer_for_objective(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"^(?:answer|ans)\s*[:\-]?\s*", "", t)
    t = re.sub(r"^option\s+", "", t)
    t = t.strip(" .;:()[]")
    return t


def _extract_mcq_letter(text: str) -> str | None:
    t = (text or "").strip()
    m = re.match(r"^\(?([A-Da-d])\)?\s*[\.\):\-]?\s*$", t)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\(?([A-Da-d])\)?\s*[\.\):\-]", t)
    if m:
        return m.group(1).upper()
    m = re.search(r"\boption\s*\(?([A-Da-d])\)?\b", t, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def _fraction_to_level_index(fraction: float, levels: list[dict[str, Any]]) -> int:
    best = 0
    best_diff = 1e9
    for i, lv in enumerate(levels):
        diff = abs(float(lv["awarded_fraction"]) - fraction)
        if diff < best_diff:
            best_diff = diff
            best = i
    return best


def _evidence_snippet(student: str, matched: set[str], limit: int = 180) -> str:
    if not student:
        return "No answer text was mapped to this question."
    if matched:
        terms = ", ".join(sorted(matched)[:8])
        return f"Relevant terms found in the response: {terms}."[:limit]
    return f"Response length {len(student.split())} words; no key reference terms matched."[:limit]


def score_criterion_heuristic(
    *,
    criterion: dict[str, Any],
    student_answer: str,
    reference_answer: str,
    question_type: str,
    accepted_alternatives: list[str] | None = None,
    question_text: str = "",
) -> dict[str, Any]:
    """Deterministic objective/theory heuristic returning a rubric level for one criterion.

    Used by the labelled offline fixture provider and as a conservative fallback
    when live providers are unavailable (never silently in production).
    """
    levels: list[dict[str, Any]] = criterion.get("levels") or LEVELS_5
    student = (student_answer or "").strip()
    cid = criterion["criterion_id"]
    zero_level = levels[0]["level_id"]
    if not student:
        return {
            "criterion_id": cid,
            "level_id": zero_level,
            "confidence": 0.95,
            "evidence": "The student response for this question is missing or blank.",
            "matched_terms": [],
        }

    if question_type in {"mcq", "true_false", "fill_blank"}:
        alts = [normalize_answer_for_objective(a) for a in (accepted_alternatives or []) if a]
        ref_norm = normalize_answer_for_objective(reference_answer)
        if ref_norm and ref_norm not in alts:
            alts.insert(0, ref_norm)
        stu_norm = normalize_answer_for_objective(student)
        matched = False
        if question_type == "mcq":
            s_letter = _extract_mcq_letter(student)
            ref_letter = _extract_mcq_letter(reference_answer) or (alts[0].upper() if alts and len(alts[0]) == 1 else None)
            matched = bool(s_letter and ref_letter and s_letter == ref_letter)
        elif question_type == "true_false":
            truthy = {"true", "t", "yes", "correct"}
            falsy = {"false", "f", "no", "incorrect"}
            s_set = {stu_norm} | ({w for w in re.findall(r"[a-z]+", stu_norm) if w in truthy | falsy})
            r_set = {normalize_answer_for_objective(a) for a in alts} | ({w for w in re.findall(r"[a-z]+", normalize_answer_for_objective(reference_answer)) if w in truthy | falsy})
            s_truth = bool(s_set & truthy)
            s_false = bool(s_set & falsy)
            r_truth = bool(r_set & truthy)
            r_false = bool(r_set & falsy)
            matched = (s_truth and r_truth and not s_false) or (s_false and r_false and not s_truth)
        else:
            matched = any(a and (stu_norm == a or (len(a) >= 4 and a in stu_norm)) for a in alts)
        level_id = levels[-1]["level_id"] if matched else zero_level
        return {
            "criterion_id": cid,
            "level_id": level_id,
            "confidence": 0.95 if matched else 0.8,
            "evidence": "Response matches the accepted official answer." if matched else "Response does not match an accepted official answer.",
            "matched_terms": [],
        }

    if question_type in {"numerical", "derivation"}:
        if cid.endswith("_c2") or "final" in criterion.get("description", "").lower():
            verification = verify_equivalence(student, reference_answer)
            if verification.get("equivalent") is True:
                return {"criterion_id": cid, "level_id": levels[-1]["level_id"], "confidence": 0.95, "evidence": "SymPy confirms the final answer is mathematically equivalent to the reference.", "matched_terms": [], "verification": verification}
            if verification.get("equivalent") is False:
                return {"criterion_id": cid, "level_id": zero_level, "confidence": 0.85, "evidence": "SymPy indicates the final answer differs numerically/symbolically from the reference.", "matched_terms": [], "verification": verification}
            # inconclusive -> positive heuristic below
        else:
            # Working/method criterion: look for steps/structure and numeric/derivation cues.
            words = content_tokens(student)
            ref_words = content_tokens(reference_answer)
            overlap = len(words & ref_words) / max(1, len(ref_words))
            has_steps = len(re.findall(r"=|→|=>|therefore|hence|step|because", student.lower())) >= 2 or len(student.split()) >= 25
            if has_steps and overlap >= 0.3:
                frac = 0.75 if overlap >= 0.5 else 0.5
                lvl = next((lv for lv in levels if abs(lv["awarded_fraction"] - frac) < 0.01), levels[min(len(levels) - 1, 2)])
                return {"criterion_id": cid, "level_id": lvl["level_id"], "confidence": 0.62, "evidence": _evidence_snippet(student, words & ref_words), "matched_terms": sorted(words & ref_words)[:8]}
            if has_steps:
                lvl = next((lv for lv in levels if abs(lv["awarded_fraction"] - 0.5) < 0.01), levels[1])
                return {"criterion_id": cid, "level_id": lvl["level_id"], "confidence": 0.55, "evidence": "Shows working steps but limited overlap with the reference method.", "matched_terms": []}
            return {"criterion_id": cid, "level_id": zero_level, "confidence": 0.65, "evidence": "No meaningful working steps detected.", "matched_terms": []}
        # fall through to semantic heuristic for inconclusive numeric
    if cid.endswith("_c2") and question_type in {"long_theory", "short_theory"} and "structure" in criterion.get("description", "").lower():
        words = student.split()
        sentences = [s for s in re.split(r"[.!?]+", student) if len(s.split()) >= 3]
        if len(words) >= 35 and len(sentences) >= 2:
            frac = 1.0
        elif len(words) >= 20:
            frac = 0.5
        elif len(words) >= 8:
            frac = 0.25
        else:
            frac = 0.0
        lvl = next((lv for lv in levels if abs(lv["awarded_fraction"] - frac) < 0.01), zero_level)
        return {"criterion_id": cid, "level_id": lvl["level_id"], "confidence": 0.7, "evidence": f"Response has {len(words)} words in {len(sentences)} sentence(s).", "matched_terms": []}

    # Semantic/keyword coverage heuristic (deliberately conservative; not the primary live method).
    expected = content_tokens(reference_answer) | content_tokens(criterion.get("description", "")) | content_tokens(question_text)
    expected = {w for w in expected if len(w) > 3}
    if not expected:
        expected = content_tokens(reference_answer)
    student_tokens = content_tokens(student)
    matched = student_tokens & expected
    coverage = len(matched) / max(1, len(expected))
    if coverage >= 0.7:
        frac = 1.0
    elif coverage >= 0.45:
        frac = 0.75
    elif coverage >= 0.25:
        frac = 0.5
    elif coverage >= 0.1:
        frac = 0.25
    else:
        frac = 0.0
    lvl = next((lv for lv in levels if abs(lv["awarded_fraction"] - frac) < 0.01), levels[_fraction_to_level_index(frac, levels)])
    confidence = round(min(0.9, 0.45 + 0.5 * coverage + (0.05 if len(student.split()) >= 12 else 0.0)), 2)
    return {
        "criterion_id": cid,
        "level_id": lvl["level_id"],
        "confidence": confidence,
        "evidence": _evidence_snippet(student, matched),
        "matched_terms": sorted(matched)[:10],
    }


def levels_to_score_criteria(levels: list[dict[str, Any]]) -> list[str]:
    """Ordered lowest-to-highest level descriptions for Decisions API score questions."""
    ordered = sorted(levels, key=lambda lv: float(lv.get("awarded_fraction", 0.0)))
    return [f"{lv.get('label', '')}: {lv.get('description', '')}".strip() for lv in ordered]


def validate_level_id(criterion: dict[str, Any], level_id: str) -> dict[str, Any] | None:
    for lv in criterion.get("levels", []):
        if lv["level_id"] == level_id:
            return lv
    return None
