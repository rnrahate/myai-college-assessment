"""Exam lifecycle state machine: the normal flow plus the preparation rollback."""

from __future__ import annotations

import itertools

import pytest

from app.core.exceptions import InvalidStateTransitionError
from app.domain import lifecycle as lc


def test_normal_flow_is_unbroken() -> None:
    """Every hop of the spec flow DRAFT -> ... -> ARCHIVED stays legal."""
    chain = [
        lc.DRAFT,
        lc.PREPARING,
        lc.READY,
        lc.OPEN,
        lc.CLOSED,
        lc.EVALUATING,
        lc.REVIEW_PENDING,
        lc.RESULTS_DECLARED,
        lc.GRIEVANCE_PERIOD,
        lc.ARCHIVED,
    ]
    for current, target in itertools.pairwise(chain):
        lc.assert_transition(current, target)


def test_preparing_can_roll_back_to_draft() -> None:
    """A terminally failed preparation returns the exam to DRAFT (never stuck)."""
    lc.assert_transition(lc.PREPARING, lc.DRAFT)
    assert lc.DRAFT in lc.ALLOWED_TRANSITIONS[lc.PREPARING]


def test_preparing_still_reaches_ready() -> None:
    lc.assert_transition(lc.PREPARING, lc.READY)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (lc.DRAFT, lc.OPEN),
        (lc.DRAFT, lc.READY),
        (lc.PREPARING, lc.OPEN),
        (lc.OPEN, lc.DRAFT),
        (lc.ARCHIVED, lc.DRAFT),
    ],
)
def test_illegal_transitions_raise(current: str, target: str) -> None:
    with pytest.raises(InvalidStateTransitionError):
        lc.assert_transition(current, target)
