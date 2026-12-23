"""Rubric construction and deterministic heuristic scoring (offline fixture path)."""

from __future__ import annotations

from ai_engine.tools.rubric_rules import (
    LEVELS_5,
    build_rubric_questions,
    content_tokens,
    normalize_answer_for_objective,
    score_criterion_heuristic,
    validate_level_id,
)


def _criterion(cid: str = "1_c1") -> dict:
    return {"criterion_id": cid, "description": "Correctness of the answer.", "max_marks": 4.0, "levels": LEVELS_5}


def test_build_rubric_questions_creates_criteria_per_question() -> None:
    questions = [
        {"q_no": "1", "text": "State Newton's second law.", "max_marks": 4.0, "question_type": "short_theory"},
        {"q_no": "2", "text": "Find the acceleration.", "max_marks": 6.0, "question_type": "numerical"},
    ]
    rq = build_rubric_questions(questions)
    assert [r["q_no"] for r in rq] == ["1", "2"]
    assert rq[0]["criteria"], "each rubric question must have criteria"
    assert rq[0]["criteria"][0]["criterion_id"].startswith("1_c")
    assert rq[0]["max_marks"] == 4.0


def test_blank_answer_scores_zero_level() -> None:
    res = score_criterion_heuristic(
        criterion=_criterion(),
        student_answer="   ",
        reference_answer="F = m a",
        question_type="short_theory",
    )
    assert res["level_id"] == "L0"
    assert res["confidence"] >= 0.9


def test_mcq_matching_accepted_alternative_scores_top_level() -> None:
    res = score_criterion_heuristic(
        criterion=_criterion(),
        student_answer="B)4 m/s^2",
        reference_answer="b",
        question_type="mcq",
        accepted_alternatives=["b"],
    )
    assert res["level_id"] == "L4"


def test_mcq_wrong_answer_scores_zero_level() -> None:
    res = score_criterion_heuristic(
        criterion=_criterion(),
        student_answer="D",
        reference_answer="b",
        question_type="mcq",
        accepted_alternatives=["b"],
    )
    assert res["level_id"] == "L0"


def test_theory_answer_length_drives_structure_criterion() -> None:
    criterion = {"criterion_id": "1_c2", "description": "Structure and clarity of the response.", "max_marks": 2.0, "levels": LEVELS_5}
    long_answer = " ".join(["word"] * 40) + ". " + " ".join(["word"] * 10) + "."
    short = "too short"
    long_res = score_criterion_heuristic(
        criterion=criterion, student_answer=long_answer, reference_answer="ref", question_type="short_theory"
    )
    short_res = score_criterion_heuristic(
        criterion=criterion, student_answer=short, reference_answer="ref", question_type="short_theory"
    )
    order = {lv["level_id"]: i for i, lv in enumerate(LEVELS_5)}
    assert order[long_res["level_id"]] > order[short_res["level_id"]]


def test_validate_level_id_accepts_known_and_rejects_unknown() -> None:
    crit = _criterion()
    assert validate_level_id(crit, "L3")["level_id"] == "L3"
    assert validate_level_id(crit, "L9") is None


def test_normalize_and_tokens_helpers() -> None:
    assert normalize_answer_for_objective("Ans: B.") == "b"
    assert normalize_answer_for_objective("Option C") == "c"
    tokens = content_tokens("Newton's second law: force equals mass times acceleration")
    assert "newton" in tokens and "law" in tokens
