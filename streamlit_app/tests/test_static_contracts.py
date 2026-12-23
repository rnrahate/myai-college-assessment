"""Static contract checks between pages and the components they reference.

These catch whole classes of runtime-only bugs that unit tests miss because
empty-state / navigation branches are rarely rendered: a page calling
``theme.<attr>`` that theme.py does not expose, or a ``goto()`` target that
``app.py`` never registers as an ``st.Page`` url_path.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit_app.components import theme

STREAMLIT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"tests"}


def _app_sources() -> list[Path]:
    return [
        path
        for path in STREAMLIT_ROOT.rglob("*.py")
        if not (EXCLUDED & set(path.relative_to(STREAMLIT_ROOT).parts))
    ]


def test_every_theme_attribute_used_by_pages_exists():
    """`theme.<name>` must resolve to a real attribute in every page/component."""
    pattern = re.compile(r"\btheme\.(\w+)")
    checked = 0
    for path in _app_sources():
        for name in pattern.findall(path.read_text(encoding="utf-8")):
            checked += 1
            assert hasattr(theme, name), (
                f"{path.name} references theme.{name} but theme.py does not define "
                f"or re-export it (would raise AttributeError at runtime)"
            )
    assert checked >= 19, f"expected the known call sites, only scanned {checked}"


def test_goto_targets_are_registered_url_paths():
    """Every helpers.goto("x") target must be an st.Page url_path in app.py."""
    goto_targets: set[str] = set()
    for path in _app_sources():
        goto_targets |= set(re.findall(r'goto\("([\w-]+)"\)', path.read_text(encoding="utf-8")))
    assert goto_targets, "expected at least one goto() call site"

    app_source = (STREAMLIT_ROOT / "app.py").read_text(encoding="utf-8")
    registered = set(re.findall(r'url_path="([\w-]+)"', app_source))

    missing = goto_targets - registered
    assert not missing, f"goto() targets with no matching st.Page url_path: {sorted(missing)}"


def test_app_registers_exactly_one_page_per_url_path():
    """Duplicate url_paths inside one role tree would break st.switch_page lookup."""
    app_source = (STREAMLIT_ROOT / "app.py").read_text(encoding="utf-8")
    # Split on the role branches so the shared notifications page (both roles)
    # is only compared within a single role's tree.
    teacher = app_source.split('if role == "teacher":')[1].split('if role == "student":')[0]
    student = app_source.split('if role == "student":')[1]
    for branch, source in (("teacher", teacher), ("student", student)):
        paths = re.findall(r'url_path="([\w-]+)"', source)
        assert len(paths) == len(set(paths)), f"duplicate url_path in {branch} tree: {paths}"


def test_no_string_switch_page_calls_remain():
    """st.switch_page(str) only resolves file paths - pages must use goto()."""
    helpers_src = (STREAMLIT_ROOT / "components" / "helpers.py").read_text(encoding="utf-8")
    # The single sanctioned call site lives inside helpers.goto().
    assert "st.switch_page(page)" in helpers_src

    offenders = [
        f"{path.name}:{lineno}"
        for path in _app_sources()
        if path.name != "helpers.py"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "st.switch_page(" in line
    ]
    assert not offenders, f"switch_page calls outside helpers.goto: {offenders}"


def test_no_deprecated_use_container_width_left():
    offenders = [
        f"{path.name}:{lineno}"
        for path in _app_sources()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "use_container_width" in line
    ]
    assert not offenders, f"use_container_width is deprecated (use width='stretch'): {offenders}"
