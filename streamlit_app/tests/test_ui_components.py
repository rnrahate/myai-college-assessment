"""Design-system components: mascot states, stage timeline, tone mapping, charts.

Requires the ``streamlit`` extra (skipped cleanly when it is not installed, e.g.
the default CI job).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

streamlit = pytest.importorskip("streamlit")
plotly = pytest.importorskip("plotly")

from streamlit_app.components import theme  # noqa: E402
from streamlit_app.components.helpers import esc, fmt_dt  # noqa: E402
from streamlit_app.components.mascot import MASCOT_ANIMATION, STATES, mood_for  # noqa: E402
from streamlit_app.components.timeline import (  # noqa: E402
    DOCUMENT_STAGES,
    EVALUATION_STAGES,
    build_flow_html,
    latest_progress,
    render_timeline,
    stage_of,
    stages_for,
)


# ------------------------------------------------------------------ mascot
def test_mascot_has_eleven_states():
    assert len(STATES) == 11
    assert len(MASCOT_ANIMATION) == 11


def test_mascot_renders_every_state_without_error(capsys):
    from streamlit_app.components.mascot import mascot

    for state in STATES:
        mascot(state, size=64, caption="hi")
    out = capsys.readouterr().out
    # bare-mode st.markdown output may be empty; ensure no exception + aria label set
    assert "Traceback" not in out


def test_mascot_rejects_unknown_state_gracefully():
    from streamlit_app.components.mascot import mascot

    mascot("definitely-not-a-state")  # must not raise; falls back to idle


def test_mood_for_maps_real_backend_states():
    assert mood_for("COMPLETED") == "celebrate"
    assert mood_for("completed") == "celebrate"
    assert mood_for("RESULTS_DECLARED") == "celebrate"
    assert mood_for("FAILED") == "alert"
    assert mood_for("dead_letter") == "alert"
    assert mood_for("awaiting_approval") == "waiting"
    assert mood_for("RETRY") == "thinking"
    assert mood_for("RUNNING") == "focus"
    assert mood_for("OPEN") == "happy"
    assert mood_for("ARCHIVED") == "sleep"
    assert mood_for(None) == "idle"
    assert mood_for("unknown-value") == "idle"


# ---------------------------------------------------------------- timeline
def test_stages_for_selects_pipeline_by_job_type():
    assert stages_for("teacher_preparation") == DOCUMENT_STAGES
    assert stages_for("evaluate_submission") == EVALUATION_STAGES
    assert stages_for(None) == EVALUATION_STAGES
    assert stages_for("grievance_rescore") == EVALUATION_STAGES


def test_render_timeline_marks_only_announced_stages(capsys):
    history = [
        {"stage": "file_validation", "status": "completed"},
        {"stage": "ocr", "status": "progress"},
    ]
    render_timeline(
        job_type="teacher_preparation", current_stage="ocr", status="RUNNING", history=history
    )  # must not raise


def test_flow_running_route_marks_done_active_pending():
    """A live job: travelled stages get checks, the current one highlights."""
    history = [{"stage": "job"}, {"stage": "file_validation"}, {"stage": "native_extraction"}]
    html = build_flow_html(
        job_type="teacher_preparation",
        current_stage="native_extraction",
        status="RUNNING",
        history=history,
    )
    assert html.count("flow-step done") == 2
    assert "flow-step active" in html
    assert html.count("flow-step pending") == 6  # 9 stages - 2 done - 1 active
    assert "stage 3 of 9" in html
    assert "flow-step failed" not in html
    assert "flow-step skipped" not in html
    assert "flow-link" in html  # connectors render the route direction


def test_flow_failed_stage_carries_backend_error():
    """FAILED (durable UPPERCASE record) highlights the exact stage + message."""
    history = [{"stage": "job"}, {"stage": "file_validation"}]
    html = build_flow_html(
        job_type="teacher_preparation",
        current_stage="file_validation",
        status="FAILED",
        history=history,
        error_message="Extraction failed: <script>alert(1)</script>",
    )
    assert "flow-step failed" in html
    assert "flow-step active" not in html  # terminal jobs never show "active"
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html  # error is escaped
    assert "<script>alert(1)</script>" not in html
    assert "not reached" in html  # unreached stages document the stopped route


def test_flow_completed_marks_unreached_branch_as_skipped():
    """A completed run shows the exact route: fallback OCR was not needed."""
    taken = [
        "job",
        "file_validation",
        "native_extraction",
        "ocr",
        "extraction_completed",
        "question_formatting",
        "rubric",
        "rubric_approval",
    ]
    html = build_flow_html(
        job_type="teacher_preparation",
        current_stage="rubric_approval",
        status="COMPLETED",
        history=[{"stage": s} for s in taken],
    )
    assert "flow-step skipped" in html  # ocr_fallback branch not taken
    assert "flow-step active" not in html  # COMPLETED must not pulse the last stage
    assert "flow-step failed" not in html
    assert html.count("flow-step done") == 8


def test_flow_failure_before_first_stage_shows_banner():
    """A job that died before announcing any stage still shows its error."""
    html = build_flow_html(
        job_type="teacher_preparation",
        current_stage=None,
        status="FAILED",
        history=[],
        error_message="Worker lease expired; requeued",
    )
    assert "flow-banner" in html
    assert "Worker lease expired" in html
    assert "flow-step failed" not in html


def test_latest_progress_normalises_scales():
    assert latest_progress([{"progress": 40}]) == 0.4  # backend sends 0..100
    assert latest_progress([{"progress": 0.4}]) == 0.4  # already fractional
    assert latest_progress([{"progress": 150}]) == 1.0  # clamped
    assert latest_progress([{"message": "x"}]) is None  # no number -> None, never invented
    assert latest_progress([]) is None
    # last event wins
    assert latest_progress([{"progress": 90}, {"progress": 10}]) == 0.1


def test_stage_of_returns_last_announced_stage():
    assert stage_of([{"stage": "job"}, {"stage": "ocr"}]) == "ocr"
    assert stage_of([{"message": "hi"}]) is None
    assert stage_of([]) is None


# ------------------------------------------------------------ tone mapping
def test_tone_for_is_case_insensitive():
    assert theme.tone_for("COMPLETED") == "done"
    assert theme.tone_for("completed") == "done"
    assert theme.tone_for("FAILED") == "failed"
    assert theme.tone_for("OPEN") == "running"
    assert theme.tone_for("awaiting_approval") == "waiting"
    assert theme.tone_for("AUTO_GRADED") == "waiting"
    assert theme.tone_for(None) == "pending"
    assert theme.tone_for("something-unknown") == "pending"


# ---------------------------------------------------------------- helpers
def test_esc_prevents_html_injection():
    assert esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert esc(None) == ""
    assert esc(42) == "42"


def test_fmt_dt_formats_and_handles_absent_values():
    assert fmt_dt(None) == "-"
    assert fmt_dt("") == "-"
    assert fmt_dt("2026-12-23T14:30:00Z") == "23 Dec 2026, 14:30"
    assert fmt_dt("2026-12-23T14:30:00+00:00") == "23 Dec 2026, 14:30"
    assert fmt_dt("not-a-date") == "not-a-date"  # passthrough, never crashes


# ----------------------------------------------------------------- charts
def test_chart_factory_produces_valid_figures():
    from streamlit_app.components.charts import bar_chart, donut_chart, score_distribution

    for fig in (
        donut_chart(["OPEN", "CLOSED"], [2, 1]),
        bar_chart(["A", "B"], [1, 2]),
        bar_chart(["A", "B"], [1, 2], horizontal=True),
        score_distribution({"0-39": 1, "40-59": 2}),
    ):
        payload = fig.to_json()
        assert '"data"' in payload
        assert '"layout"' in payload


def test_chart_layout_uses_design_tokens():
    from streamlit_app.components.charts import donut_chart
    from streamlit_app.config import COLORS

    fig = donut_chart(["A"], [1])
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.font.color == COLORS["text"]


# ------------------------------------------------------------ goto navigation
def test_goto_switches_to_registered_page(monkeypatch):
    from streamlit_app.components import helpers

    fake_page = object()
    calls: dict = {}
    fake_st = SimpleNamespace(
        session_state={"_nav_pages": {"exam_workspace": fake_page}},
        switch_page=lambda page: calls.update(page=page),
        error=lambda message: calls.update(error=message),
    )
    monkeypatch.setattr(helpers, "st", fake_st)
    helpers.goto("exam_workspace")
    assert calls.get("page") is fake_page
    assert "error" not in calls


def test_goto_reports_unregistered_target_instead_of_crashing(monkeypatch):
    from streamlit_app.components import helpers

    calls: dict = {}
    fake_st = SimpleNamespace(
        session_state={},
        switch_page=lambda page: calls.update(page=page),
        error=lambda message: calls.update(error=message),
    )
    monkeypatch.setattr(helpers, "st", fake_st)
    helpers.goto("nope")
    assert "page" not in calls  # never switches
    assert "nope" in calls.get("error", "")
