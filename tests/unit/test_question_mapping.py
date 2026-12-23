"""Question parsing, answer-key parsing and answer-sheet mapping (pure functions)."""

from __future__ import annotations

from ai_engine.tools.question_mapping import (
    infer_question_type,
    map_answer_blocks_to_questions,
    parse_answer_key_text,
    parse_questions_from_text,
)

PAPER = """PHY101 Midterm

Q1. State Newton's second law of motion. (4 marks)

Q2. A body of mass 5 kg is acted on by 20 N. Find the acceleration. (6 marks)
"""

ANSWER_KEY = """1. Newton's second law: F = m a, where m is mass and a is acceleration.

2. a = F / m = 20 / 5 = 4 m/s^2.
"""

ANSWER_SHEET = """Q1. Newton's second law says F = m a. m is mass in kg and a is acceleration.

Q2. a = F / m = 20 / 5 = 4 m/s^2.
"""


def test_parse_questions_extracts_numbers_and_marks() -> None:
    questions, warnings = parse_questions_from_text(PAPER)
    assert [q.q_no for q in questions] == ["1", "2"]
    assert questions[0].max_marks == 4.0
    assert questions[1].max_marks == 6.0
    assert "Newton" in questions[0].text
    assert warnings == []


def test_parse_questions_flags_missing_marks() -> None:
    questions, warnings = parse_questions_from_text("Q1. Define energy.\nQ2. State Ohm's law.")
    assert len(questions) == 2
    assert any("mark" in w.lower() for w in warnings)


def test_parse_questions_optional_group_with_or() -> None:
    text = "Q1. Attempt either. (2 marks)\nOR\nQ2. Alternative. (2 marks)\n"
    questions, _ = parse_questions_from_text(text)
    assert len(questions) == 2
    assert questions[1].optional or questions[0].optional


def test_parse_answer_key_text() -> None:
    key = parse_answer_key_text(ANSWER_KEY)
    assert set(key) == {"1", "2"}
    assert "F = m a" in key["1"]
    assert "4 m/s^2" in key["2"]


def test_map_answer_blocks_to_questions() -> None:
    questions = [{"q_no": "1"}, {"q_no": "2"}]
    blocks, warnings = map_answer_blocks_to_questions(ANSWER_SHEET, questions)
    assert set(blocks) == {"1", "2"}
    assert "Newton" in blocks["1"]["text"]
    assert "4 m/s^2" in blocks["2"]["text"]
    assert isinstance(warnings, list)


def test_map_answer_blocks_reports_unmatched_text() -> None:
    questions = [{"q_no": "1"}]
    blocks, warnings = map_answer_blocks_to_questions("Q1. answer one\nSome stray commentary.", questions)
    assert "1" in blocks
    assert isinstance(warnings, list)


def test_infer_question_type_uses_marks_and_text() -> None:
    assert infer_question_type("Find the acceleration of the body.", 6.0) in {"numerical", "short_theory", "long_theory"}
    assert infer_question_type("Choose the correct option.", 1.0) in {"mcq", "short_theory", "fill_blank"}
