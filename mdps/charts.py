"""Plotly figures used by the app."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .config import RISK_BANDS

BLUE = "#257de0"  # "lowers risk" / single-series colour
RED = "#ec4647"  # "raises risk"
GRAY = "#9c9c9c"
FONT = dict(family="Inter, system-ui, sans-serif")


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=10, r=10, t=30, b=10))
    fig.update_layout(
        height=height,
        font=FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        **kw,
    )
    return fig


def risk_gauge(probability: float, colour: str) -> go.Figure:
    steps = []
    lower = 0.0
    for upper, _label, band_colour in RISK_BANDS:
        steps.append({"range": [lower * 100, min(upper, 1.0) * 100], "color": _tint(band_colour, 0.28)})
        lower = upper
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 44}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100], "ticksuffix": "%"},
                "bar": {"color": colour, "thickness": 0.35},
                "steps": steps,
                "borderwidth": 0,
                "threshold": {"line": {"color": GRAY, "width": 2}, "thickness": 0.8, "value": 50},
            },
        )
    )
    return _layout(fig, 230, margin=dict(l=40, r=40, t=20, b=0))


def contributions(df: pd.DataFrame, top: int = 8) -> go.Figure:
    """Horizontal bars: + raises risk (red), - lowers risk (blue)."""
    d = df.head(top).iloc[::-1]  # largest at the top
    pts = d["contribution"] * 100
    fig = go.Figure()
    for name, mask, colour in (("Raises risk", pts > 0, RED), ("Lowers risk", pts <= 0, BLUE)):
        sub = d[mask]
        if sub.empty:
            continue
        fig.add_bar(
            x=pts[mask],
            y=sub["display"],
            orientation="h",
            name=name,
            marker=dict(color=colour, cornerradius=4),
            text=[f"{v:+.1f}" for v in pts[mask]],
            textposition="outside",
            cliponaxis=False,
            customdata=sub[["value_text", "reference_text"]],
            hovertemplate="<b>%{y}</b><br>Changes risk by %{x:+.1f} points<br>"
            "Typical value: %{customdata[1]}<extra></extra>",
        )
    span = max(1.0, float(pts.abs().max()) * 1.35)
    fig.update_xaxes(
        range=[-span, span],
        title="Risk change (points)",
        zeroline=True,
        zerolinecolor=GRAY,
        zerolinewidth=1,
        showgrid=False,
    )
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=list(d["display"]))
    return _layout(
        fig,
        60 + 34 * len(d),
        barmode="relative",
        bargap=0.35,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )


def roc_curve(fpr: list[float], tpr: list[float], auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRAY, dash="dash", width=1),
        name="Random guess", hoverinfo="skip",
    )
    fig.add_scatter(
        x=fpr, y=tpr, mode="lines", line=dict(color=BLUE, width=2, shape="hv"),
        name=f"Model (AUC {auc:.2f})",
        hovertemplate="False-positive rate %{x:.2f}<br>True-positive rate %{y:.2f}<extra></extra>",
    )
    fig.update_xaxes(title="False-positive rate (1 − specificity)", range=[0, 1], constrain="domain")
    fig.update_yaxes(title="True-positive rate (sensitivity)", range=[0, 1.02], scaleanchor="x")
    return _layout(fig, 360, legend=dict(x=0.98, y=0.04, xanchor="right", yanchor="bottom"))


def confusion(cm: list[list[int]], negative: str, positive: str) -> go.Figure:
    labels = [negative, positive]
    total = sum(sum(r) for r in cm)
    text = [[f"<b>{v}</b><br>{v / total:.0%}" for v in row] for row in cm]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=[f"Predicted<br>{label}" for label in labels],
            y=[f"Actually<br>{label}" for label in labels],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#cce3fd"], [1, "#519ced"]],  # light enough for dark text
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate="%{y} · %{x}: %{z} patients<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(textfont=dict(color="#191919"), selector=dict(type="heatmap"))
    return _layout(fig, 360)


def importance(rows: list[dict], labels: dict[str, str], top: int = 12) -> go.Figure:
    d = pd.DataFrame(rows).head(top).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=d["mean"],
            y=[labels.get(f, f) for f in d["feature"]],
            orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            error_x=dict(type="data", array=d["std"], color=GRAY, thickness=1, width=3),
            hovertemplate="<b>%{y}</b><br>ROC-AUC drop when shuffled: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Drop in ROC-AUC when this input is shuffled", zeroline=True, zerolinecolor=GRAY)
    fig.update_yaxes(showgrid=False)
    return _layout(fig, 60 + 28 * len(d), bargap=0.35)


def _tint(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
