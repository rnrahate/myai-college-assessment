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


def test_session_persistence_is_wired_end_to_end():
    """Reload survival: sid helpers, restore hook, gateway sync, backend routes."""
    app_src = (STREAMLIT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "def _restore_ui_session(" in app_src
    assert "_restore_ui_session()" in app_src  # actually invoked from main()

    session_src = (STREAMLIT_ROOT / "state" / "session.py").read_text(encoding="utf-8")
    assert 'SID_PARAM = "sid"' in session_src
    for fn in ("current_sid", "set_sid", "clear_sid", "restore_auth"):
        assert f"def {fn}(" in session_src, f"session.py is missing {fn}"

    gateway_src = (STREAMLIT_ROOT / "api" / "gateway.py").read_text(encoding="utf-8")
    for fn in ("_sync_ui_session", "drop_ui_session"):
        assert f"def {fn}(" in gateway_src, f"gateway.py is missing {fn}"
    assert "drop_ui_session()" in gateway_src  # invoked on logout

    repo_root = STREAMLIT_ROOT.parent
    auth_src = (repo_root / "app" / "api" / "v1" / "auth.py").read_text(encoding="utf-8")
    assert '"/ui-session"' in auth_src  # save/load/delete routes exist
    store_src = (repo_root / "infrastructure" / "redis" / "sessions.py").read_text(encoding="utf-8")
    assert "setex" in store_src  # TTL-bound, not a plain set


def test_workspace_tab_reads_use_the_ttl_cache():
    """Workspace list GETs go through _tab_get so reruns don't storm the API."""
    ws = (STREAMLIT_ROOT / "screens" / "exam_workspace.py").read_text(encoding="utf-8")
    assert "def _tab_get(" in ws
    assert "def _tab_cache_clear(" in ws
    assert ws.count("_tab_get(") >= 5  # exam + audit + jobs + questions + rubrics
    assert ws.count("_tab_cache_clear()") >= 6  # cleared after every mutation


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


def test_submission_replace_uses_put():
    """The backend ``PUT /submissions/{id}`` is PUT-only: a POST would 405.

    Regression: the replace button previously called ``client.upload()`` which
    hardcoded POST, so students could never correct a submission.
    """
    exams_src = (STREAMLIT_ROOT / "screens" / "student_exams.py").read_text(encoding="utf-8")
    block = re.search(
        r'client\.upload\(\s*f"/api/v1/submissions/\{submission_id\}".*?\)',
        exams_src,
        re.DOTALL,
    )
    assert block, "replace-submission upload call site not found"
    assert 'method="PUT"' in block.group(0), (
        "replace submission must call client.upload(..., method='PUT') to match "
        "the backend route"
    )


def test_no_blank_spacer_writes():
    """Empty ``st.write("")`` spacers made every screen look loosely packed."""
    offenders = [
        f"{path.name}:{lineno}"
        for path in _app_sources()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if 'st.write("")' in line
    ]
    assert not offenders, f"blank st.write('') spacers (use theme/CSS spacing): {offenders}"
