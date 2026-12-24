"""Exam lifecycle state machine.

DRAFT -> PREPARING -> READY -> OPEN -> CLOSED -> EVALUATING -> REVIEW_PENDING
      -> RESULTS_DECLARED -> GRIEVANCE_PERIOD -> ARCHIVED
"""

from __future__ import annotations

from app.core.exceptions import InvalidStateTransitionError

DRAFT = "DRAFT"
PREPARING = "PREPARING"
READY = "READY"
OPEN = "OPEN"
CLOSED = "CLOSED"
EVALUATING = "EVALUATING"
REVIEW_PENDING = "REVIEW_PENDING"
RESULTS_DECLARED = "RESULTS_DECLARED"
GRIEVANCE_PERIOD = "GRIEVANCE_PERIOD"
ARCHIVED = "ARCHIVED"

ALL_STATUSES: list[str] = [
    DRAFT,
    PREPARING,
    READY,
    OPEN,
    CLOSED,
    EVALUATING,
    REVIEW_PENDING,
    RESULTS_DECLARED,
    GRIEVANCE_PERIOD,
    ARCHIVED,
]

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    DRAFT: {PREPARING},
    # DRAFT is a recovery path: a terminal preparation failure returns the exam to
    # draft so the teacher can fix the document and retry (never stuck in PREPARING).
    PREPARING: {READY, DRAFT},
    READY: {OPEN},
    OPEN: {CLOSED},
    CLOSED: {EVALUATING},
    EVALUATING: {REVIEW_PENDING},
    REVIEW_PENDING: {RESULTS_DECLARED},
    RESULTS_DECLARED: {GRIEVANCE_PERIOD},
    GRIEVANCE_PERIOD: {ARCHIVED},
    ARCHIVED: set(),
}

# States in which students may see the exam metadata (status visible regardless; paper only OPEN).
PAPER_VISIBLE_STATUSES = {OPEN}
# States in which results are visible to students.
RESULT_VISIBLE_STATUSES = {RESULTS_DECLARED, GRIEVANCE_PERIOD, ARCHIVED}

# Metadata fields editable only before the exam opens (and never after).
EDITABLE_WHILE = {
    "title": {DRAFT, PREPARING, READY},
    "exam_type": {DRAFT, PREPARING, READY},
    "instructions": {DRAFT, PREPARING, READY},
    "opens_at": {DRAFT, PREPARING, READY},
    "deadline_at": {DRAFT, PREPARING, READY},
    "grievance_deadline_at": {DRAFT, PREPARING, READY},
    "policy": {DRAFT, PREPARING, READY},
    "tavily_enabled": {DRAFT, PREPARING, READY, OPEN},
}


def can_transition(current: str, target: str) -> bool:
    return target in ALLOWED_TRANSITIONS.get(current, set())


def assert_transition(current: str, target: str) -> None:
    if not can_transition(current, target):
        raise InvalidStateTransitionError(
            f"Illegal exam state transition {current} -> {target}.",
            details={"from": current, "to": target, "allowed": sorted(ALLOWED_TRANSITIONS.get(current, set()))},
        )


def field_editable(field_name: str, status: str) -> bool:
    allowed = EDITABLE_WHILE.get(field_name)
    if allowed is None:
        return False
    return status in allowed


def results_visible(status: str) -> bool:
    return status in RESULT_VISIBLE_STATUSES


def paper_visible(status: str) -> bool:
    return status in PAPER_VISIBLE_STATUSES
