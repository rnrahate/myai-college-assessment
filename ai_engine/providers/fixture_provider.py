"""Explicitly labelled deterministic offline fixture provider.

This provider is NEVER claimed to be real inference. It exists so the real graph
and business paths can be exercised without live cost or credentials. Every usage
record and evaluation produced in this mode carries mode='offline_fixture'. It is
blocked in production by the gateway unless explicitly overridden by the owner.
"""

from __future__ import annotations

import time
from typing import Any

from ai_engine.providers.base import AdapterRequest, AdapterResponse
from ai_engine.tools import rubric_rules
from ai_engine.tools.question_mapping import (
    map_answer_blocks_to_questions,
    parse_answer_key_text,
    parse_questions_from_text,
    split_alternatives,
)


class FixtureProvider:
    name = "fixture"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def estimate_tokens(self, payload: dict[str, Any]) -> int:
        text = str(payload.get("text") or payload.get("student_answer") or payload.get("input") or "")
        return max(1, len(text) // 4)

    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        task = request.task
        payload = request.payload
        started = time.perf_counter()
        handler = getattr(self, f"_task_{task}", None)
        if handler is None:
            # Generic fallback for tasks without a specific deterministic fixture.
            output = {"fixture": True, "task": task, "note": "No deterministic fixture handler for this task."}
        else:
            output = handler(payload)
        tokens = self.estimate_tokens(payload)
        latency_ms = int((time.perf_counter() - started) * 1000)
        self.calls.append({"task": task, "mode": "offline_fixture", "tokens": tokens})
        confidence = output.get("confidence") if isinstance(output, dict) else None
        return AdapterResponse(
            output=output if isinstance(output, dict) else {"result": output},
            input_tokens=tokens,
            output_tokens=0,
            latency_ms=latency_ms,
            meta={"mode": "offline_fixture", "task": task},
            confidence=confidence if isinstance(confidence, (int, float)) else None,
        )

    # --------- task handlers ---- -----
    def _task_classification(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._choose(payload)

    def _task_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._choose(payload)

    def _choose(self, payload: dict[str, Any]) -> dict[str, Any]:
        options: dict[str, str] = payload.get("options") or {}
        if payload.get("fixture_choice") in options:
            choice = payload["fixture_choice"]
            probs = {k: (0.86 if k == choice else round(0.14 / max(1, len(options) - 1), 4)) for k in options}
            return {"choice": choice, "confidence": 0.86, "probabilities": probs}
        text_tokens = rubric_rules.content_tokens(str(payload.get("text", "")))
        scores: dict[str, int] = {}
        for opt, desc in options.items():
            desc_tokens = rubric_rules.content_tokens(f"{opt} {desc}")
            scores[opt] = len(text_tokens & desc_tokens)
        if not scores:
            return {"choice": "", "confidence": 0.0, "probabilities": {}}
        best = max(scores.values())
        winners = [k for k, v in scores.items() if v == best]
        choice = winners[0]
        total = sum(scores.values()) or 1
        probs = {k: round(v / total, 4) if total else 0.0 for k, v in scores.items()}
        if best == 0:
            probs = {k: round(1 / len(scores), 4) for k in scores}
            return {"choice": choice, "confidence": 0.3, "probabilities": probs}
        return {"choice": choice, "confidence": round(min(0.9, 0.5 + best / max(1, len(text_tokens)) * 0.4), 2), "probabilities": probs}

    def _task_document_formatting(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", ""))
        mode = payload.get("mode", "questions")
        if mode == "questions":
            qs, warnings = parse_questions_from_text(text)
            return {"questions": [q.to_dict() for q in qs], "warnings": warnings, "confidence": 0.8 if qs else 0.2}
        return {"text": text, "confidence": 0.5}

    def _task_question_mapping(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", ""))
        questions = payload.get("questions") or []
        mapped, warnings = map_answer_blocks_to_questions(text, questions)
        return {"answers": [{"q_no": k, **v} for k, v in mapped.items()], "warnings": warnings, "confidence": 0.85 if mapped else 0.2}

    def _task_rubric_generation(self, payload: dict[str, Any]) -> dict[str, Any]:
        questions = payload.get("questions") or []
        return {"questions": rubric_rules.build_rubric_questions(questions), "notes": "Deterministic offline fixture rubric proposal."}

    def _task_rubric_scoring(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = payload.get("question") or {}
        rubric_question = payload.get("rubric_question") or {}
        student_answer = str(payload.get("student_answer", ""))
        reference = str(payload.get("reference_answer", rubric_question.get("reference_answer", "")))
        qtype = payload.get("question_type") or rubric_question.get("question_type") or question.get("question_type") or "short_theory"
        accepted = payload.get("accepted_alternatives") or rubric_question.get("accepted_alternatives") or []
        results = []
        for crit in rubric_question.get("criteria", []):
            res = rubric_rules.score_criterion_heuristic(
                criterion=crit,
                student_answer=student_answer,
                reference_answer=reference,
                question_type=qtype,
                accepted_alternatives=accepted,
                question_text=str(question.get("text", "")),
            )
            results.append({k: v for k, v in res.items() if k in {"criterion_id", "level_id", "confidence", "evidence"}})
        confidences = [float(r.get("confidence") or 0.0) for r in results]
        return {
            "criteria": results,
            "question_confidence": round(min(confidences), 2) if confidences else 0.0,
            "reasoning_summary": "Offline fixture heuristic scoring against rubric levels.",
        }

    def _task_grievance_rescore(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._task_rubric_scoring(payload)

    def _task_feedback_generation(self, payload: dict[str, Any]) -> dict[str, Any]:
        q_no = payload.get("q_no", "")
        awarded = payload.get("awarded_marks", 0)
        max_marks = payload.get("max_marks", 0)
        crit_results = payload.get("criterion_results") or []
        flags = payload.get("flags") or []
        if payload.get("student_answer_empty"):
            feedback = f"Q{q_no}: No answer was detected for this question, so no marks were awarded. Please ensure your response is clearly labelled with the question number."
        else:
            parts = [f"Q{q_no}: You scored {awarded} out of {max_marks}."]
            for c in crit_results:
                desc = c.get("feedback_hint") or c.get("description") or "criterion"
                ev = c.get("evidence") or ""
                parts.append(f"{desc} ({c.get('awarded_marks')}/{c.get('max_marks')}): {ev}".strip())
            if float(awarded or 0) < float(max_marks or 0) * 0.5:
                parts.append("Focus on covering the key concepts from the official reference more completely.")
            else:
                parts.append("Keep supporting your answer with clear reasoning and accurate terminology.")
            feedback = " ".join(parts)
        if flags:
            feedback += " Note: parts of this response were flagged for teacher review; marks may be adjusted."
        return {"feedback": feedback[:1200], "confidence": 0.8}

    def _task_vision_interpretation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._vision(payload)

    def _task_diagram_interpretation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._vision(payload)

    def _vision(self, payload: dict[str, Any]) -> dict[str, Any]:
        fixture = payload.get("fixture_interpretation")
        if fixture:
            return {"interpretation": str(fixture), "confidence": 0.82, "requires_review": False}
        ocr_text = str(payload.get("ocr_text") or "").strip()
        if ocr_text:
            return {
                "interpretation": f"Offline fixture summary of diagram region text: {ocr_text[:300]}",
                "confidence": 0.6,
                "requires_review": False,
            }
        return {
            "interpretation": "",
            "confidence": 0.0,
            "requires_review": True,
            "note": "No fixture interpretation supplied; region must be reviewed.",
        }

    def _task_hard_reasoning_escalation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"result": payload.get("fixture_result", ""), "confidence": 0.5}

    def _task_feedback_escalation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._task_feedback_generation(payload)

    def _task_rubric_scoring_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._task_rubric_scoring(payload)

    # Helpers used by other deterministic tools (e.g., answer key parsing in fixtures)
    @staticmethod
    def parse_key(text: str) -> dict[str, str]:
        return parse_answer_key_text(text)

    @staticmethod
    def alternatives(text: str) -> list[str]:
        return split_alternatives(text)
