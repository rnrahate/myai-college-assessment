"""Observability tests: Langfuse/LangSmith facade, sanitisation, metrics.

Fully offline: fake tracer clients, monkeypatched langsmith.trace, no network calls
and no real credentials.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

from infrastructure.observability.langfuse_client import LangfuseTracer, sanitize
from infrastructure.observability.langsmith_client import LangSmithTracer
from infrastructure.observability.metrics import METRICS
from infrastructure.observability.tracing import Observability, get_observability


def _settings(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "langfuse_enabled": False,
        "langfuse_public_key": SimpleNamespace(get_secret_value=lambda: "pk-test"),
        "langfuse_secret_key": SimpleNamespace(get_secret_value=lambda: "sk-test"),
        "langfuse_base_url": "https://cloud.langfuse.com",
        "langsmith_tracing": False,
        "langsmith_api_key": SimpleNamespace(get_secret_value=lambda: "ls-test"),
        "langsmith_project": "myai-college-test",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.spans: list[FakeObservation] = []

    def create_event(self, **kwargs: Any) -> None:
        self.events.append(kwargs)

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        obs = FakeObservation()
        self.spans.append(obs)
        return obs

    def flush(self) -> None:
        return None


# --------------------------------------------------------------------------- sanitize
def test_sanitize_truncates_and_reduces() -> None:
    out = sanitize({"a": "x" * 1000, "b": [1, 2, 3], "c": {"d": object()}, "e": 1.5, "f": True})
    assert out["a"].startswith("x") and out["a"].endswith("...") and len(out["a"]) <= 504
    assert out["b"] == [1, 2, 3]
    assert out["c"]["d"] == "object"
    assert out["e"] == 1.5 and out["f"] is True
    assert sanitize("plain") == "plain"
    assert sanitize(object()) == "object"


def test_sanitize_redacts_credentials() -> None:
    out = sanitize(
        {
            "langsmith_api_key": "ls-super-secret-value",
            "token": "abc123",
            "Authorization": "Bearer xyz",
            "client_secret": "shh",
            "job_id": "job-1",  # normal identifiers pass through
            "nested": {"api_key": "pk-live-123", "page_no": 3},
        }
    )
    assert out["langsmith_api_key"] == "***"
    assert out["token"] == "***"
    assert out["Authorization"] == "***"
    assert out["client_secret"] == "***"
    assert out["job_id"] == "job-1"
    assert out["nested"]["api_key"] == "***"
    assert out["nested"]["page_no"] == 3
    import json

    assert "super-secret" not in json.dumps(out)


# --------------------------------------------------------------------------- facade (disabled)
def test_facade_disabled_is_noop() -> None:
    obs = Observability(_settings())
    assert obs.enabled is False
    assert obs.status == {
        "langfuse_enabled": False,
        "langfuse_available": False,
        "langsmith_enabled": False,
        "langsmith_available": False,
    }
    obs.trace_event("job.started", metadata={"job_id": "j1"})  # must not raise
    with obs.span("graph.run", metadata={"workflow": "master"}):
        pass
    obs.flush()


def test_get_observability_is_safe_on_mocks() -> None:
    assert get_observability(SimpleNamespace()) is None
    assert get_observability(None) is None
    real = Observability(_settings())
    assert get_observability(SimpleNamespace(observability=real)) is real


# --------------------------------------------------------------------------- langfuse
def test_langfuse_span_records_success_and_error() -> None:
    tracer = LangfuseTracer(_settings())
    assert tracer.enabled is False and tracer.available is False
    tracer.enabled = True
    tracer.available = True
    fake = FakeLangfuseClient()
    tracer._client = fake

    with tracer.span("graph.run", metadata={"workflow": "master"}):
        time.sleep(0.001)
    assert len(fake.spans) == 1
    assert fake.spans[0].updates and fake.spans[0].updates[0]["output"]["duration_ms"] >= 0

    with pytest.raises(ValueError, match="boom"), tracer.span("job.execute"):
        raise ValueError("boom")
    err_update = fake.spans[1].updates[0]
    assert err_update["level"] == "ERROR"
    assert err_update["status_message"] == "ValueError"
    assert err_update["output"]["error"] == "ValueError"

    tracer.trace_event("job.stage", metadata={"stage": "ocr", "status": "completed", "secret": "x" * 5000})
    assert fake.events[0]["name"] == "job.stage"
    assert len(fake.events[0]["metadata"]["secret"]) <= 504
    tracer.flush()


def test_langfuse_unavailable_client_fails_open() -> None:
    tracer = LangfuseTracer(_settings(langfuse_enabled=True))
    # Constructor either succeeds (available) or fails open (available=False) - never raises.
    tracer.enabled = True
    tracer.available = True

    class Broken:
        def start_observation(self, **kwargs: Any) -> Any:
            raise RuntimeError("network down")

        def create_event(self, **kwargs: Any) -> None:
            raise RuntimeError("network down")

    tracer._client = Broken()
    with tracer.span("graph.run"):
        pass  # must not raise
    tracer.trace_event("job.started")  # must not raise
    tracer.flush()


# --------------------------------------------------------------------------- langsmith
def test_langsmith_enabled_sets_env_and_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    import langsmith

    tracer = LangSmithTracer(_settings(langsmith_tracing=True))
    assert tracer.enabled and tracer.available

    import os

    assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
    assert os.environ.get("LANGCHAIN_PROJECT") == "myai-college-test"

    ended: list[dict[str, Any]] = []

    class FakeRun:
        def __init__(self) -> None:
            self.error: str | None = None
            self.outputs: dict[str, Any] | None = None

        def __enter__(self) -> FakeRun:
            return self

        def __exit__(self, *args: Any) -> bool:
            ended.append({"outputs": self.outputs, "error": self.error})
            return False

        def end(self, outputs: Any = None) -> None:
            self.outputs = outputs

    monkeypatch.setattr(langsmith, "trace", lambda *args, **kwargs: FakeRun())

    with tracer.span("job.execute", metadata={"job_type": "evaluate_submission"}):
        pass
    assert ended and ended[0]["outputs"]["duration_ms"] >= 0 and ended[0]["error"] is None

    with pytest.raises(RuntimeError, match="graph exploded"), tracer.span("graph.run"):
        raise RuntimeError("graph exploded")
    assert ended[1]["outputs"]["error"] == "RuntimeError"

    tracer.trace_event("job.completed", metadata={"job_id": "j1"})
    assert ended[2]["outputs"] == {"status": "ok"}

    tracer.flush()  # must not raise


def test_langsmith_disabled_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    tracer = LangSmithTracer(_settings(langsmith_tracing=True, langsmith_api_key=SimpleNamespace(get_secret_value=lambda: "")))
    assert tracer.enabled and not tracer.available
    with tracer.span("graph.run"):
        pass
    tracer.trace_event("job.started")


# --------------------------------------------------------------------------- langchain handler
def test_langchain_handler_gated_by_trace_io() -> None:
    # Disabled tracer -> always None.
    off = LangfuseTracer(_settings())
    assert off.langchain_handler() is None

    # Enabled but TRACE_IO_ENABLED=false (default) -> None: node inputs/outputs (which
    # may contain student answers) must not leave the process.
    enabled = LangfuseTracer(_settings(langfuse_enabled=True))
    enabled.enabled = True
    enabled.available = True
    enabled._client = FakeLangfuseClient()
    enabled._public_key = "pk-test"
    assert enabled.langchain_handler() is None

    # Enabled + TRACE_IO_ENABLED=true -> LangChain callback handler available.
    with_io = LangfuseTracer(_settings(langfuse_enabled=True, trace_io_enabled=True))
    with_io.enabled = True
    with_io.available = True
    with_io._client = FakeLangfuseClient()
    with_io._public_key = "pk-test"
    handler = with_io.langchain_handler()
    assert handler is not None
    assert handler is with_io.langchain_handler()  # cached

    # Facade delegates safely.
    obs = Observability(_settings(trace_io_enabled=True))
    assert obs.langchain_handler() is None  # backend disabled -> None


def test_langsmith_hides_io_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in ("LANGCHAIN_HIDE_INPUTS", "LANGCHAIN_HIDE_OUTPUTS"):
        monkeypatch.delenv(key, raising=False)
    LangSmithTracer(_settings(langsmith_tracing=True))
    assert os.environ.get("LANGCHAIN_HIDE_INPUTS") == "true"
    assert os.environ.get("LANGCHAIN_HIDE_OUTPUTS") == "true"


# --------------------------------------------------------------------------- metrics
def test_metrics_lifecycle() -> None:
    METRICS.reset()
    METRICS.inc("jobs_claimed")
    METRICS.inc("jobs_claimed")
    METRICS.observe("graph_run_ms", 12.5)
    METRICS.observe("graph_run_ms", 27.5)
    snap = METRICS.snapshot()
    assert snap["counters"]["jobs_claimed"] == 2
    assert snap["timings"]["graph_run_ms"]["count"] == 2
    assert snap["timings"]["graph_run_ms"]["avg_ms"] == 20.0
    METRICS.reset()
    assert METRICS.snapshot()["counters"] == {}
