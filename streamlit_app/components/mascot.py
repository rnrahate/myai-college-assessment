"""Original geometric robot mascot - pure inline SVG, no external assets.

Design: white body, brand-orange outlines, gold/yellow features. Eleven
expressions are selected by a single ``state`` argument; the CSS animation class
comes from :data:`MASCOT_ANIMATION` so motion is tied to real backend state
(live job, error, success...) and honours ``prefers-reduced-motion``.
"""

from __future__ import annotations

import html

# state -> CSS animation class ("" = static, no idle loop by design).
MASCOT_ANIMATION: dict[str, str] = {
    "idle": "",
    "waiting": "blink",
    "thinking": "think",
    "focus": "",
    "curious": "",
    "happy": "blink",
    "proud": "blink",
    "celebrate": "celebrate",
    "alert": "alert",
    "sad": "",
    "sleep": "",
}

STATES: tuple[str, ...] = tuple(MASCOT_ANIMATION)

_EYES: dict[str, tuple[str, str, str]] = {
    # state: (left eye, right eye, extra face marks)
    "idle": ('<circle cx="42" cy="52" r="5"/>', '<circle cx="78" cy="52" r="5"/>', ""),
    "waiting": ('<circle cx="42" cy="52" r="5"/>', '<circle cx="78" cy="52" r="5"/>',
                '<path d="M40 40h8M72 40h8" class="brow"/>'),
    "thinking": ('<rect x="37" y="50" width="10" height="4" rx="2"/>',
                 '<circle cx="78" cy="52" r="5"/>',
                 '<path d="M34 40h14" class="brow"/><path d="M84 44l6-6" class="brow"/>'),
    "focus": ('<rect x="37" y="49" width="10" height="6" rx="3"/>',
              '<rect x="73" y="49" width="10" height="6" rx="3"/>',
              '<path d="M34 41h14M72 41h14" class="brow"/>'),
    "curious": ('<circle cx="42" cy="53" r="4"/>',
                '<circle cx="78" cy="50" r="7"/>',
                '<path d="M68 38q10-6 18 0" class="brow"/>'),
    "happy": ('<path d="M36 52q6-8 12 0" fill="none" stroke-width="4"/>',
              '<path d="M72 52q6-8 12 0" fill="none" stroke-width="4"/>',
              '<circle cx="30" cy="62" r="4" class="cheek"/><circle cx="90" cy="62" r="4" class="cheek"/>'),
    "proud": ('<path d="M36 52q6-7 12 0" fill="none" stroke-width="4"/>',
              '<path d="M72 52q6-7 12 0" fill="none" stroke-width="4"/>',
              '<path d="M34 41q7-5 14-1M72 40q7-4 14 1" class="brow"/>'),
    "celebrate": ('<path d="M36 52q6-9 12 0" fill="none" stroke-width="4"/>',
                  '<path d="M72 52q6-9 12 0" fill="none" stroke-width="4"/>',
                  '<path d="M24 30l4 8M96 30l-4 8M60 18v8" class="spark"/>'),
    "alert": ('<circle cx="42" cy="52" r="6"/><circle cx="78" cy="52" r="6"/>',
              "",
              '<path d="M33 39l16 6M87 39l-16 6" class="brow"/>'),
    "sad": ('<circle cx="42" cy="54" r="5"/><circle cx="78" cy="54" r="5"/>',
            "",
            '<path d="M34 42l12 5M86 42l-12 5" class="brow"/>'),
    "sleep": ('<path d="M36 52h12M72 52h12" fill="none" stroke-width="4"/>', "",
              '<text x="88" y="34" class="zz">z</text>'),
}

_MOUTH: dict[str, str] = {
    "idle": '<rect x="50" y="68" width="20" height="4" rx="2"/>',
    "waiting": '<rect x="52" y="68" width="16" height="4" rx="2"/>',
    "thinking": '<path d="M50 70q10-6 20-2" fill="none" stroke-width="4"/>',
    "focus": '<rect x="52" y="69" width="16" height="3" rx="1.5"/>',
    "curious": '<circle cx="60" cy="70" r="5"/>',
    "happy": '<path d="M48 66q12 12 24 0" fill="none" stroke-width="4"/>',
    "proud": '<path d="M50 68q10 8 20 0" fill="none" stroke-width="4"/>',
    "celebrate": '<path d="M46 64q14 16 28 0z" fill="#18181B" stroke="none"/>',
    "alert": '<ellipse cx="60" cy="70" rx="7" ry="6"/>',
    "sad": '<path d="M50 74q10-8 20 0" fill="none" stroke-width="4"/>',
    "sleep": '<path d="M52 70q8 5 16 0" fill="none" stroke-width="4"/>',
}


def mascot(
    state: str = "idle",
    *,
    size: int = 96,
    caption: str = "",
    key: str | None = None,
) -> None:
    """Render the mascot. ``state`` must be one of :data:`STATES`.

    Animation only applies while the state maps to motion and the user has not
    requested reduced motion (handled in CSS).
    """
    import streamlit as st

    state = state if state in MASCOT_ANIMATION else "idle"
    anim = MASCOT_ANIMATION[state]
    left_eye, right_eye, marks = _EYES[state]
    mouth = _MOUTH[state]
    cls = f"mascot {anim}".strip()
    scale = size / 120.0
    caption_html = (
        f'<div class="meta" style="text-align:center;margin-top:4px;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    svg = f"""
<svg class="{cls}" width="{size}" height="{int(120 * scale)}" viewBox="0 0 120 120"
     role="img" aria-label="Assistant robot: {state}" key="{key or state}">
  <g fill="#FFFFFF" stroke="#F97316" stroke-width="3" stroke-linecap="round"
     stroke-linejoin="round">
    <!-- antenna -->
    <line x1="60" y1="24" x2="60" y2="12"/>
    <circle cx="60" cy="9" r="5" fill="#FACC15"/>
    <!-- head -->
    <rect x="24" y="24" width="72" height="56" rx="10"/>
    <!-- body -->
    <path d="M38 84h44l6 26H32z"/>
    <line x1="52" y1="94" x2="68" y2="94"/>
    <!-- arms -->
    <path d="M34 90l-12 10M86 90l12 10"/>
    <!-- legs -->
    <path d="M46 110v8M74 110v8"/>
  </g>
  <g class="mascot-eyes" fill="#18181B" stroke="#18181B" stroke-width="3"
     stroke-linecap="round">
    {left_eye}
    {right_eye}
  </g>
  <g fill="none" stroke="#18181B" stroke-width="3" stroke-linecap="round">
    {mouth}
  </g>
  <g class="mascot-marks" stroke="#F97316" stroke-width="3" fill="none"
     stroke-linecap="round">
    {marks}
  </g>
</svg>{caption_html}"""
    st.markdown(svg, unsafe_allow_html=True)


def mood_for(status: str | None) -> str:
    """Derive a mascot mood from REAL backend status values (never simulated)."""
    value = str(status or "").lower()
    if value in {"completed", "completed_with_warnings", "results_declared", "done"}:
        return "celebrate"
    if value in {"failed", "dead_letter", "error"}:
        return "alert"
    if value in {"awaiting_approval", "awaiting_review", "needs_review", "review_pending"}:
        return "waiting"
    if value in {"retry", "fallback", "paused"}:
        return "thinking"
    if value in {"queued", "started", "progress", "running", "preparing", "evaluating"}:
        return "focus"
    if value in {"open", "ready", "declared"}:
        return "happy"
    if value in {"closed", "archived"}:
        return "sleep"
    if value in {"rejected", "upheld"}:
        return "proud"
    return "idle"


__all__ = ["MASCOT_ANIMATION", "STATES", "mascot", "mood_for"]
