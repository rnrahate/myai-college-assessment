"""Deterministic mark arithmetic, optional-question rules and validation.

Agents never own score arithmetic: these pure Python functions validate and
compute totals from criterion-level marks.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

_EPS = 1e-6


def round_marks(value: float, policy: str = "nearest_0.5") -> float:
    quantum = {
        "none": None,
        "nearest_0.25": Decimal("0.25"),
        "nearest_0.5": Decimal("0.5"),
        "nearest_1": Decimal("1"),
    }.get(policy)
    if quantum is None:
        return float(round(value + _EPS, 4))
    d = Decimal(str(value))
    rounded = (d / quantum).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * quantum
    return float(rounded)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(Decimal(str(value)))
    except (InvalidOperation, ValueError, TypeError):
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def criterion_marks_from_level(max_marks: float, awarded_fraction: float) -> float:
    frac = clamp(safe_float(awarded_fraction, 0.0), 0.0, 1.0)
    return round(max_marks * frac, 4)


def sum_criterion_marks(criteria: list[dict[str, Any]], q_max: float) -> float:
    total = 0.0
    for c in criteria:
        total += safe_float(c.get("awarded_marks"), 0.0)
    return clamp(round(total, 4), 0.0, q_max)


def validate_question_scores(question_scores: list[dict[str, Any]], questions: list[dict[str, Any]]) -> list[str]:
    """Return a list of validation problems (empty == valid)."""
    problems: list[str] = []
    by_q = {str(q["q_no"]): q for q in questions}
    seen: set[str] = set()
    for qs in question_scores:
        q_no = str(qs.get("q_no"))
        if q_no in seen:
            problems.append(f"duplicate score for question {q_no}")
        seen.add(q_no)
        q = by_q.get(q_no)
        if q is None:
            problems.append(f"score for unknown question {q_no}")
            continue
        q_max = float(q["max_marks"])
        awarded = safe_float(qs.get("awarded_marks"))
        if awarded < -_EPS or awarded > q_max + _EPS:
            problems.append(f"question {q_no} awarded {awarded} outside [0, {q_max}]")
        criteria = qs.get("criteria") or []
        if criteria:
            csum = sum(safe_float(c.get("awarded_marks")) for c in criteria)
            if abs(csum - awarded) > 0.011:
                problems.append(f"question {q_no} criterion sum {round(csum, 4)} != awarded {awarded}")
            for c in criteria:
                if safe_float(c.get("awarded_marks")) < -_EPS:
                    problems.append(f"question {q_no} criterion {c.get('criterion_id')} negative")
                if safe_float(c.get("awarded_marks")) > safe_float(c.get("max_marks"), q_max) + _EPS:
                    problems.append(f"question {q_no} criterion {c.get('criterion_id')} exceeds criterion max")
    for q_no in by_q:
        if q_no not in seen:
            problems.append(f"missing score for question {q_no}")
    return problems


def compute_total(
    question_scores: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    rounding_policy: str = "nearest_0.5",
) -> float:
    """Compute exam total honouring optional-question selection rules.

    Mandatory questions always count. For each optional group the best awarded
    mark among the group is counted (only one optional question per group).
    Optional questions outside any named group are treated as best-N? They are
    ignored unless grouped; the rubric generation assigns optional_group.
    """
    q_map = {str(q["q_no"]): q for q in questions}
    score_map = {str(s.get("q_no")): s for s in question_scores}
    total = 0.0
    optional_groups: dict[str, list[str]] = {}
    for q in questions:
        q_no = str(q["q_no"])
        if q.get("optional"):
            group = q.get("optional_group") or f"__single_{q_no}"
            optional_groups.setdefault(group, []).append(q_no)
        else:
            total += clamp(safe_float(score_map.get(q_no, {}).get("awarded_marks")), 0.0, float(q["max_marks"]))
    for _group, q_nos in optional_groups.items():
        candidates = []
        for q_no in q_nos:
            q = q_map.get(q_no)
            if not q:
                continue
            awarded = clamp(safe_float(score_map.get(q_no, {}).get("awarded_marks")), 0.0, float(q["max_marks"]))
            candidates.append(awarded)
        if candidates:
            total += max(candidates)
    return round_marks(total, rounding_policy)


def validate_rubric_totals(rubric_questions: list[dict[str, Any]], exam_max_marks: float) -> list[str]:
    """Validate rubric criteria against official question max marks and exam max marks."""
    warnings: list[str] = []
    mandatory_total = 0.0
    optional_groups: dict[str, float] = {}
    for rq in rubric_questions:
        q_no = str(rq.get("q_no"))
        q_max = safe_float(rq.get("max_marks"))
        criteria = rq.get("criteria") or []
        if not criteria:
            warnings.append(f"question {q_no} has no criteria")
            continue
        csum = sum(safe_float(c.get("max_marks")) for c in criteria)
        if abs(csum - q_max) > 0.011:
            warnings.append(f"question {q_no} criteria sum {round(csum, 4)} does not equal question max {q_max}")
        for c in criteria:
            levels = c.get("levels") or []
            if len(levels) < 2:
                warnings.append(f"question {q_no} criterion {c.get('criterion_id')} has fewer than 2 levels")
            fractions = [safe_float(lv.get("awarded_fraction")) for lv in levels]
            if fractions and not any(abs(f - 0.0) <= 0.001 for f in fractions):
                warnings.append(f"question {q_no} criterion {c.get('criterion_id')} has no zero level")
            if fractions and not any(f >= 0.999 for f in fractions):
                warnings.append(f"question {q_no} criterion {c.get('criterion_id')} has no full-credit level")
        if rq.get("optional"):
            group = rq.get("optional_group") or f"__single_{q_no}"
            optional_groups[group] = max(optional_groups.get(group, 0.0), q_max)
        else:
            mandatory_total += q_max
    max_possible = mandatory_total + sum(optional_groups.values())
    if abs(max_possible - exam_max_marks) > 0.011:
        warnings.append(
            f"maximum possible marks {round(max_possible, 4)} (mandatory + best optional per group) does not equal exam max_marks {exam_max_marks}"
        )
    return warnings
