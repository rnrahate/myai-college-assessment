"""Plotly chart factory, restyled to the Swiss design tokens.

All series come from real backend aggregates (dashboard counts, evaluation
status, marks) - the frontend never computes or invents numbers.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from streamlit_app.config import COLORS

_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Helvetica Neue, sans-serif", color=COLORS["text"], size=12),
    margin=dict(l=8, r=8, t=32, b=8),
    showlegend=False,
    xaxis=dict(gridcolor=COLORS["border"], zeroline=False, linecolor=COLORS["border"]),
    yaxis=dict(gridcolor=COLORS["border"], zeroline=False, linecolor=COLORS["border"]),
)

_SERIES_COLORS = [
    COLORS["brand"],
    COLORS["accent"],
    COLORS["text_secondary"],
    COLORS["success"],
    COLORS["error"],
    COLORS["highlight"],
]


def bar_chart(
    labels: list[str],
    values: list[float],
    *,
    title: str = "",
    color: str | None = None,
    horizontal: bool = False,
) -> go.Figure:
    """Single-series bar chart (counts by status, subjects, etc.)."""
    trace: go.Bar
    if horizontal:
        trace = go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=dict(color=color or COLORS["brand"], line=dict(width=0)),
            text=values,
            textposition="outside",
        )
    else:
        trace = go.Bar(
            x=labels,
            y=values,
            marker=dict(color=color or COLORS["brand"], line=dict(width=0)),
            text=values,
            textposition="outside",
        )
    fig = go.Figure(data=[trace])
    fig.update_layout(title=title, **_LAYOUT)
    if horizontal:
        fig.update_layout(xaxis=dict(gridcolor=COLORS["border"], zeroline=False), yaxis=dict(autorange="reversed"))
    return fig


def donut_chart(labels: list[str], values: list[float], *, title: str = "") -> go.Figure:
    """Status distribution donut with flat palette slices and thin separators."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(
                    colors=[_SERIES_COLORS[i % len(_SERIES_COLORS)] for i in range(len(labels))],
                    line=dict(color=COLORS["bg"], width=2),
                ),
                textinfo="label+value",
                textfont_size=11,
            )
        ]
    )
    fig.update_layout(title=title, **_LAYOUT, height=300)
    return fig


def score_distribution(
    buckets: dict[str, int], *, title: str = "Score distribution"
) -> go.Figure:
    """Histogram-style bars for declared result bands (labels + counts from API)."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(buckets),
                y=list(buckets.values()),
                marker=dict(color=COLORS["accent"], line=dict(color=COLORS["brand"], width=1)),
            )
        ]
    )
    fig.update_layout(title=title, **_LAYOUT)
    return fig


def progress_serie(labels: list[str], values: list[float], *, title: str = "") -> go.Figure:
    """Line chart for per-question / per-stage progression."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=labels,
                y=values,
                mode="lines+markers",
                line=dict(color=COLORS["brand"], width=2),
                marker=dict(color=COLORS["brand"], size=6),
                fill="tozeroy",
                fillcolor="rgba(249,115,22,0.10)",
            )
        ]
    )
    fig.update_layout(title=title, **_LAYOUT)
    return fig


def as_dict(fig: go.Figure) -> dict[str, Any]:  # pragma: no cover - helper
    return fig.to_dict()
