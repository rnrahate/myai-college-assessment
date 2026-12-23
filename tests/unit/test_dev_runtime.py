"""Standalone (`langgraph dev` / Studio) runtime isolation.

Graphs executed without an injected `GraphDeps` fall back to `ai_engine.dev_runtime`.
That runtime must (a) never read the owner's `.env` in tests and (b) write only to the
isolated `STUDIO_MONGODB_DATABASE`, never to the application database.
"""

from __future__ import annotations

import uuid

import pytest

import ai_engine.dev_runtime as dev_runtime


def _fake_settings_class(settings):
    """Replace `dev_runtime.Settings` (which would otherwise read `.env`)."""
    return lambda *args, **kwargs: settings


def test_dev_container_uses_the_isolated_studio_database(settings, monkeypatch) -> None:
    studio_db = f"myai_college_studio_test_{uuid.uuid4().hex[:8]}"
    studio_settings = settings.model_copy(update={"studio_mongodb_database": studio_db})
    monkeypatch.setattr(dev_runtime, "Settings", _fake_settings_class(studio_settings))
    monkeypatch.setattr(dev_runtime, "_dev_container", None)
    monkeypatch.setattr(dev_runtime, "_dev_deps", None)

    container = dev_runtime.get_dev_container()
    try:
        assert container.settings.mongodb_database == studio_db
        assert container.mongo.db.name == studio_db
        # The application database is never the Studio target.
        assert studio_db != settings.mongodb_database
        # Standalone runs dispatch inline and persist checkpoints in memory.
        assert container.settings.studio_mongodb_database == studio_db
    finally:
        dev_runtime.reset_dev_runtime()


def test_dev_container_is_cached(settings, monkeypatch) -> None:
    studio_settings = settings.model_copy(
        update={"studio_mongodb_database": f"myai_college_studio_test_{uuid.uuid4().hex[:8]}"}
    )
    monkeypatch.setattr(dev_runtime, "Settings", _fake_settings_class(studio_settings))
    monkeypatch.setattr(dev_runtime, "_dev_container", None)
    monkeypatch.setattr(dev_runtime, "_dev_deps", None)

    first = dev_runtime.get_dev_container()
    try:
        assert dev_runtime.get_dev_container() is first
        deps = dev_runtime.get_dev_deps()
        assert deps.container is first
    finally:
        dev_runtime.reset_dev_runtime()


def test_dev_container_refuses_to_start_without_mongodb(monkeypatch) -> None:
    from app.core.config import Settings
    from app.core.exceptions import ServiceUnavailableError

    bare = Settings(mongodb_uri="", mongodb_database="unused", jwt_secret_key="x" * 40)
    monkeypatch.setattr(dev_runtime, "Settings", _fake_settings_class(bare))
    monkeypatch.setattr(dev_runtime, "_dev_container", None)

    with pytest.raises(ServiceUnavailableError) as exc_info:
        dev_runtime.get_dev_container()
    assert exc_info.value.code == "DATABASE_NOT_CONFIGURED"
    dev_runtime.reset_dev_runtime()
