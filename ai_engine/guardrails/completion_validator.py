"""Deterministic completion gates for document extraction and evaluation graphs.

The graphs never ask a model whether work is finished: these pure functions check
page accounting, question coverage, score validity and required artifacts.
"""

from __future__ import annotations

from typing import Any

from app.domain.marks import validate_question_scores


def validate_extraction_artifact(artifact: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    total = int(artifact.get("total_pages") or 0)
    pages = artifact.get("pages") or []
    if total <= 0:
        problems.append("document has no pages")
    if len(pages) != total:
        problems.append(f"page accounting mismatch: {len(pages)} recorded vs {total} expected")
    seen = {int(p.get("page_no", 0)) for p in pages}
    if total and seen != set(range(1, total + 1)):
        problems.append("page numbers are not a complete 1..N sequence")
    for p in pages:
        if p.get("needs_ocr") and p.get("ocr_status") not in {"resolved", "fallback", "unresolved"}:
            problems.append(f"page {p.get('page_no')} OCR state unresolved/not attempted")
    if not str(artifact.get("text") or "").strip() and not artifact.get("unresolved_pages"):
        problems.append("no text extracted and no unresolved pages recorded")
    return problems


def validate_evaluation_state(
    *,
    questions: list[dict[str, Any]],
    question_scores: dict[str, dict[str, Any]],
    max_marks: float,
) -> list[str]:
    """Check that every frozen question has a valid score before finalisation."""
    problems: list[str] = []
    scores = list(question_scores.values())
    expected_nos = [str(q["q_no"]) for q in questions]
    got = {str(s.get("q_no")) for s in scores}
    for q_no in expected_nos:
        if q_no not in got:
            problems.append(f"missing score for question {q_no}")
    for q_no in got:
        if q_no not in expected_nos:
            problems.append(f"score for unknown question {q_no}")
    problems.extend(validate_question_scores(scores, questions))
    if max_marks <= 0:
        problems.append("exam max_marks must be positive")
    return problems


def is_evaluation_complete(evaluation: dict[str, Any], questions: list[dict[str, Any]]) -> bool:
    scores = {str(s.get("q_no")): s for s in evaluation.get("question_scores") or []}
    if len(scores) != len(questions):
        return False
    return not validate_question_scores(list(scores.values()), questions)


def validate_rubric_proposal(rubric_questions: list[dict[str, Any]], questions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalise a proposed rubric so criteria always sum to official question marks.

    Returns (normalised_questions, warnings). Unknown questions are dropped and missing
    questions are reported; the caller may reject the proposal.
    """
    warnings: list[str] = []
    q_by_no = {str(q["q_no"]): q for q in questions}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rq in rubric_questions:
        q_no = str(rq.get("q_no", ""))
        if q_no not in q_by_no:
            warnings.append(f"rubric references unknown question {q_no}")
            continue
        if q_no in seen:
            warnings.append(f"duplicate rubric question {q_no}")
            continue
        seen.add(q_no)
        q = q_by_no[q_no]
        q_max = float(q["max_marks"])
        crit_in = rq.get("criteria") or []
        crit_out: list[dict[str, Any]] = []
        raw_sum = 0.0
        for i, c in enumerate(crit_in):
            try:
                cm = float(c.get("max_marks", 0.0))
            except (TypeError, ValueError):
                cm = 0.0
            if cm <= 0:
                cm = 0.0
            levels = []
            for j, lv in enumerate(c.get("levels") or []):
                frac = lv.get("awarded_fraction")
                try:
                    frac = max(0.0, min(1.0, float(frac)))
                except (TypeError, ValueError):
                    frac = 0.0
                levels.append(
                    {
                        "level_id": str(lv.get("level_id") or f"L{j}"),
                        "label": str(lv.get("label") or f"Level {j}")[:80],
                        "description": str(lv.get("description") or "")[:500],
                        "awarded_fraction": frac,
                    }
                )
            if len(levels) < 2:
                warnings.append(f"question {q_no} criterion {i + 1} had fewer than 2 levels; template levels applied")
                levels = [
                    {"level_id": "L0", "label": "Incorrect or missing", "description": "No relevant correct content.", "awarded_fraction": 0.0},
                    {"level_id": "L1", "label": "Partially correct", "description": "Some correct elements with gaps or errors.", "awarded_fraction": 0.5},
                    {"level_id": "L2", "label": "Complete and correct", "description": "Fully correct against the official reference.", "awarded_fraction": 1.0},
                ]
            # Ensure a zero level and full-credit level exist.
            if not any(abs(lv["awarded_fraction"]) <= 0.001 for lv in levels):
                levels.insert(0, {"level_id": "L0", "label": "Incorrect or missing", "description": "No relevant correct content.", "awarded_fraction": 0.0})
                warnings.append(f"question {q_no} criterion {i + 1} lacked a zero level; added")
            if not any(lv["awarded_fraction"] >= 0.999 for lv in levels):
                levels.append({"level_id": f"L{len(levels)}", "label": "Complete and correct", "description": "Fully correct against the official reference.", "awarded_fraction": 1.0})
                warnings.append(f"question {q_no} criterion {i + 1} lacked a full-credit level; added")
            # Unique level ids
            used: set[str] = set()
            for j, lv in enumerate(levels):
                lid = lv["level_id"]
                if lid in used:
                    lid = f"L{j}"
                    lv["level_id"] = lid
                used.add(lid)
            crit_out.append(
                {
                    "criterion_id": str(c.get("criterion_id") or f"{q_no}_c{i + 1}"),
                    "description": str(c.get("description") or "Correctness against the reference answer.")[:500],
                    "max_marks": cm,
                    "levels": levels,
                }
            )
            raw_sum += cm
        if not crit_out:
            crit_out = [
                {
                    "criterion_id": f"{q_no}_c1",
                    "description": "Correctness and completeness of the core content against the reference answer.",
                    "max_marks": q_max,
                    "levels": [
                        {"level_id": "L0", "label": "Incorrect or missing", "description": "No relevant correct content; blank, off-topic, or fundamentally wrong.", "awarded_fraction": 0.0},
                        {"level_id": "L1", "label": "Minimal", "description": "Only isolated relevant fragments; misses the main requirement.", "awarded_fraction": 0.25},
                        {"level_id": "L2", "label": "Partially correct", "description": "Covers part of the required content but has significant gaps or errors.", "awarded_fraction": 0.5},
                        {"level_id": "L3", "label": "Mostly correct", "description": "Covers nearly all required content with minor omissions or imprecision.", "awarded_fraction": 0.75},
                        {"level_id": "L4", "label": "Complete and correct", "description": "Fully correct, complete and accurate against the official reference.", "awarded_fraction": 1.0},
                    ],
                }
            ]
            warnings.append(f"question {q_no} had no criteria; default criterion applied")
            raw_sum = q_max
        # Normalise criterion max marks to sum exactly to q_max (Python owns arithmetic).
        if abs(raw_sum - q_max) > 0.005 or raw_sum <= 0:
            if raw_sum <= 0:
                share = round(q_max / len(crit_out), 4)
                for c in crit_out:
                    c["max_marks"] = share
                crit_out[-1]["max_marks"] = round(q_max - share * (len(crit_out) - 1), 4)
            else:
                scale = q_max / raw_sum
                for c in crit_out:
                    c["max_marks"] = round(c["max_marks"] * scale, 4)
                diff = round(q_max - sum(c["max_marks"] for c in crit_out), 4)
                crit_out[-1]["max_marks"] = round(crit_out[-1]["max_marks"] + diff, 4)
            warnings.append(f"question {q_no} criterion totals normalised to official max {q_max}")
        for c in crit_out:
            if c["max_marks"] <= 0:
                c["max_marks"] = round(q_max / len(crit_out), 4)
        out.append(
            {
                "q_no": q_no,
                "max_marks": q_max,
                "question_type": q.get("question_type", "short_theory"),
                "criteria": crit_out,
                "reference_answer": str(q.get("answer_text") or rq.get("reference_answer") or ""),
                "accepted_alternatives": list(q.get("accepted_answers") or rq.get("accepted_alternatives") or []),
                "source_refs": list(q.get("source_refs") or []),
                "optional": bool(q.get("optional", False)),
                "optional_group": q.get("optional_group"),
            }
        )
    for q_no in q_by_no:
        if q_no not in seen:
            warnings.append(f"rubric missing question {q_no}")
    return out, warnings
