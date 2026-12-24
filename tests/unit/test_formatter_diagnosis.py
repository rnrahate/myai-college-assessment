"""Zero-question diagnosis: the teacher-facing explanation for a failed extraction.

A random text image (or an answer key uploaded in the question-paper slot) must
produce a clear "0 questions extracted ... and here is why" message instead of a
generic failure - see ai_engine.agents.formatter._diagnose_missing_questions.
"""

from __future__ import annotations

from ai_engine.agents.formatter import _diagnose_missing_questions


def test_blank_scan_reports_no_text() -> None:
    message, kind = _diagnose_missing_questions("   \n  ")
    assert kind == "no_text"
    assert "0 questions extracted" in message
    assert "no readable text" in message


def test_answer_key_in_paper_slot_is_detected() -> None:
    message, kind = _diagnose_missing_questions(
        "ANSWER KEY\n1. F = ma\n2. v = u + at\n3. E = mc2"
    )
    assert kind == "answer_key_detected"
    assert "answer key" in message.lower()
    assert "0 questions extracted" in message


def test_random_text_reports_missing_numbered_questions() -> None:
    message, kind = _diagnose_missing_questions(
        "the quick brown fox jumps over the lazy dog random screenshot text"
    )
    assert kind == "no_numbered_questions"
    assert "0 questions extracted" in message
    assert "numbered" in message


def test_all_messages_tell_the_teacher_what_to_do_next() -> None:
    for sample in ("", "answer key solutions", "lorem ipsum without numbers"):
        message, _kind = _diagnose_missing_questions(sample)
        assert "start preparation again" in message or "re-upload" in message
