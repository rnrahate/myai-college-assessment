"""Typed output contracts for model/tool responses and deterministic validation helpers.

Python (never the model) owns identifier checks, score bounds, level conversion and
arithmetic. Provider outputs failing schema checks raise ProviderSchemaError at the
gateway; semantic checks (unknown criterion IDs, invalid levels) are validated here.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProviderOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")


class CriterionJudgement(ProviderOutput):
    criterion_id: str
    level_id: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: str = Field(default="", max_length=600)

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence_str(cls, v: Any) -> str:
        return str(v)[:600] if v is not None else ""


class ScoringOutput(ProviderOutput):
    criteria: list[CriterionJudgement] = Field(default_factory=list)
    question_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning_summary: str = Field(default="", max_length=1000)


class RubricGenOutput(ProviderOutput):
    questions: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = Field(default="", max_length=2000)


class FeedbackOutput(ProviderOutput):
    feedback: str = Field(min_length=1, max_length=2500)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ChoiceOutput(ProviderOutput):
    choice: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class VisionOutput(ProviderOutput):
    interpretation: str = Field(default="", max_length=4000)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    requires_review: bool = False


class MappingOutput(ProviderOutput):
    answers: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FormattingOutput(ProviderOutput):
    questions: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def validate_scoring_output(output: dict[str, Any], rubric_question: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate a scoring response against the frozen rubric question.

    Returns (criteria_results, problems). Criteria results contain criterion_id,
    level_id, awarded_fraction, awarded_marks, max_marks, confidence, evidence.
    """
    problems: list[str] = []
    criteria_spec = {c["criterion_id"]: c for c in rubric_question.get("criteria", [])}
    raw = output.get("criteria") or []
    by_id: dict[str, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            problems.append("criterion entry is not an object")
            continue
        cid = str(item.get("criterion_id", ""))
        if cid not in criteria_spec:
            problems.append(f"unknown criterion_id {cid}")
            continue
        if cid in by_id:
            problems.append(f"duplicate criterion_id {cid}")
            continue
        by_id[cid] = item
    results: list[dict[str, Any]] = []
    for cid, spec in criteria_spec.items():
        item = by_id.get(cid)
        if item is None:
            problems.append(f"missing criterion {cid}")
            continue
        level_id = str(item.get("level_id", ""))
        level = next((lv for lv in spec.get("levels", []) if lv["level_id"] == level_id), None)
        if level is None:
            problems.append(f"invalid level_id {level_id} for criterion {cid}")
            continue
        fraction = max(0.0, min(1.0, float(level.get("awarded_fraction", 0.0))))
        max_marks = float(spec.get("max_marks", 0.0))
        conf = item.get("confidence")
        results.append(
            {
                "criterion_id": cid,
                "description": spec.get("description", ""),
                "level_id": level_id,
                "level_label": level.get("label", ""),
                "awarded_fraction": fraction,
                "max_marks": max_marks,
                "awarded_marks": round(max_marks * fraction, 4),
                "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                "evidence": str(item.get("evidence") or "")[:600],
            }
        )
    return results, problems


def clamp_confidence(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default
