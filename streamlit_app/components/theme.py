"""Theme bootstrap: injects the design-system CSS and page header primitives."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

# Design-system primitives defined in sibling modules, re-exported so pages can
# use the single `theme.*` surface (explicit aliases = intentional re-exports).
from streamlit_app.components.helpers import empty_state as empty_state
from streamlit_app.components.mascot import mascot as mascot
from streamlit_app.config import COLORS

_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def inject_css() -> None:
    """Load the design system once per browser session."""
    if st.session_state.get("_myai_css_loaded"):
        return
    # Render first, flag second: if the markdown ever failed, the next run
    # retries instead of leaving the session permanently unstyled.
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    st.session_state["_myai_css_loaded"] = True


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    """Swiss-grid page header: mono eyebrow, large title, secondary subtitle."""
    sub = f'<p class="subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="page-header"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1>{sub}</div>",
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def card(content: str, *, tone: str = "") -> None:
    """Render a bordered card from pre-built HTML (caller escapes user data)."""
    cls = f"card {tone}".strip()
    st.markdown(f'<div class="{cls}">{content}</div>', unsafe_allow_html=True)


def progress_bar(fraction: float | None, *, active: bool) -> None:
    """Progress bound to REAL backend progress (None => indeterminate live state).

    Never fabricates a percentage: when the backend sends no numeric progress the
    bar runs indeterminate while the job status is live, and freezes otherwise.
    """
    pct = 0.0 if fraction is None else max(0.0, min(1.0, fraction)) * 100
    cls = "progress-live indeterminate" if (active and fraction is None) else "progress-live"
    st.markdown(
        f'<div class="{cls}"><span style="width:{pct:.1f}%"></span></div>',
        unsafe_allow_html=True,
    )


def tone_for(status: str | None) -> str:
    """Map a backend status/lifecycle value to a badge tone (see config.STATUS_TONE).

    Case-insensitive: durable job records use UPPERCASE, progress events and the
    exam lifecycle use their own casing.
    """
    from streamlit_app.config import STATUS_TONE

    value = str(status or "")
    return STATUS_TONE.get(value, STATUS_TONE.get(value.upper(), STATUS_TONE.get(value.lower(), "pending")))


def badge(label: str, status: str | None) -> None:
    """Small uppercase status pill coloured by real backend state."""
    tone = tone_for(status)
    st.markdown(f'<span class="badge {tone}">{label}</span>', unsafe_allow_html=True)


def brand_color() -> str:
    return COLORS["brand"]
