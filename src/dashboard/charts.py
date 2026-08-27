"""
Pure chart functions: (data) -> plotly.graph_objects.Figure.

No Streamlit calls.  All functions are independently testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Colour palette ─────────────────────────────────────────────────────────────

_BLUE   = "#1f77b4"
_ORANGE = "#ff7f0e"
_GREEN  = "#2ca02c"
_RED    = "#d62728"
_GREY   = "#aaaaaa"
_BG     = "#0e1117"
_PAPER  = "#262730"


def _base_layout(**kwargs) -> dict:
    return dict(
        paper_bgcolor=_PAPER,
        plot_bgcolor=_BG,
        font=dict(color="#fafafa", size=12),
        margin=dict(l=40, r=20, t=40, b=40),
        **kwargs,
    )


# ── Cumulative returns ─────────────────────────────────────────────────────────


def cumulative_returns_chart(
    returns_fixed: pd.Series,
    returns_drift: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    title: str = "Cumulative Return",
) -> go.Figure:
    """Line chart of cumulative total return."""
    fig = go.Figure()

    def _cumret(r: pd.Series) -> pd.Series:
        return (1 + r).cumprod() - 1

    fig.add_trace(go.Scatter(
        x=returns_fixed.index,
        y=_cumret(returns_fixed) * 100,
        name="Portfolio (fixed weights)",
        line=dict(color=_BLUE, width=2),
    ))

    if returns_drift is not None:
        fig.add_trace(go.Scatter(
            x=returns_drift.index,
            y=_cumret(returns_drift) * 100,
            name="Portfolio (buy & hold)",
            line=dict(color=_ORANGE, width=1.5, dash="dash"),
        ))

    if benchmark is not None:
        fig.add_trace(go.Scatter(
            x=benchmark.index,
            y=_cumret(benchmark) * 100,
            name="Benchmark",
            line=dict(color=_GREY, width=1.5, dash="dot"),
        ))

    fig.update_layout(
        title=title,
        yaxis_title="Cumulative Return (%)",
        xaxis_title="",
        **_base_layout(),
    )
    return fig


# ── Underwater / drawdown ──────────────────────────────────────────────────────


def underwater_chart(returns: pd.Series, title: str = "Drawdown") -> go.Figure:
    """Area chart showing the portfolio underwater (drawdown) over time."""
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    dd = (wealth / peak - 1) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index,
        y=dd.values,
        fill="tozeroy",
        name="Drawdown",
        line=dict(color=_RED, width=1),
        fillcolor="rgba(214, 39, 40, 0.25)",
    ))
    fig.update_layout(
        title=title,
        yaxis_title="Drawdown (%)",
        xaxis_title="",
        **_base_layout(),
    )
    return fig


# ── Weights treemap ────────────────────────────────────────────────────────────


def weights_treemap(weights: pd.Series, title: str = "Portfolio Weights") -> go.Figure:
    """Treemap of portfolio weights."""
    pos = weights[weights > 0]
    fig = go.Figure(go.Treemap(
        labels=pos.index.tolist(),
        parents=[""] * len(pos),
        values=(pos * 100).round(2).tolist(),
        texttemplate="%{label}<br>%{value:.1f}%",
        marker=dict(colorscale="Blues"),
    ))
    fig.update_layout(title=title, **_base_layout())
    return fig


# ── Correlation heatmap ────────────────────────────────────────────────────────


def correlation_heatmap(corr: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    """Diverging correlation heatmap, centred at 0, fixed [-1, 1] domain."""
    labels = corr.columns.tolist()
    z = corr.values

    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        zmin=-1,
        zmax=1,
        colorscale="RdBu",
        reversescale=True,
        colorbar=dict(title="ρ", tickvals=[-1, -0.5, 0, 0.5, 1]),
        text=np.round(z, 2),
        texttemplate="%{text:.2f}",
    ))
    fig.update_layout(
        title=title,
        xaxis=dict(tickangle=-45),
        **_base_layout(height=500),
    )
    return fig


# ── Rolling correlation ────────────────────────────────────────────────────────


def rolling_correlation_chart(
    rolling_corr: pd.Series,
    window: int = 63,
    title: str = "Rolling Correlation (63-day)",
) -> go.Figure:
    """Line chart of rolling correlation between candidate and portfolio."""
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=_GREY, dash="dash", width=1))
    fig.add_trace(go.Scatter(
        x=rolling_corr.index,
        y=rolling_corr.values,
        name=f"{window}-day rolling corr",
        line=dict(color=_BLUE, width=2),
    ))
    fig.update_layout(
        title=title,
        yaxis=dict(title="Correlation", range=[-1.2, 1.2]),
        xaxis_title="",
        **_base_layout(),
    )
    return fig


# ── MCTR bar chart ─────────────────────────────────────────────────────────────


def mctr_chart(
    mctr_before: pd.DataFrame,
    mctr_after: pd.DataFrame | None = None,
    title: str = "Marginal Contribution to Risk",
) -> go.Figure:
    """Grouped bar chart of MCTR before/after."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Before",
        x=mctr_before.index.tolist(),
        y=(mctr_before["mctr"] * 100).round(3).tolist(),
        marker_color=_BLUE,
    ))
    if mctr_after is not None:
        fig.add_trace(go.Bar(
            name="After",
            x=mctr_after.index.tolist(),
            y=(mctr_after["mctr"] * 100).round(3).tolist(),
            marker_color=_ORANGE,
        ))
    fig.update_layout(
        title=title,
        yaxis_title="MCTR (% of portfolio vol)",
        barmode="group",
        **_base_layout(),
    )
    return fig


# ── Weight sweep scatter ───────────────────────────────────────────────────────


def sweep_chart(
    sweep_df: pd.DataFrame,
    title: str = "Risk / Return by Candidate Weight",
) -> go.Figure:
    """Scatter: x=annualised vol, y=annualised return, colour=Sharpe.
    The 'no-harm range' is shaded; the in-sample argmax is labelled.
    """
    if sweep_df.empty:
        return go.Figure()

    fig = go.Figure()

    # No-harm range
    no_harm = sweep_df[sweep_df.get("is_no_harm", False) == True]  # noqa: E712
    if not no_harm.empty:
        fig.add_trace(go.Scatter(
            x=no_harm["ann_vol"] * 100,
            y=no_harm["ann_return_geo"] * 100,
            mode="lines",
            name="No-harm range",
            line=dict(color=_GREEN, width=4),
        ))

    # Full sweep path
    fig.add_trace(go.Scatter(
        x=sweep_df["ann_vol"] * 100,
        y=sweep_df["ann_return_geo"] * 100,
        mode="markers",
        name="Weight sweep",
        marker=dict(
            color=sweep_df["sharpe"],
            colorscale="Viridis",
            size=6,
            colorbar=dict(title="Sharpe"),
            showscale=True,
        ),
        text=[f"w={w:.0%}" for w in sweep_df.index],
        hovertemplate="%{text}<br>Vol=%{x:.1f}%<br>Ret=%{y:.1f}%",
    ))

    # Mark w=0 (current portfolio)
    w0 = sweep_df.iloc[0]
    fig.add_trace(go.Scatter(
        x=[w0["ann_vol"] * 100],
        y=[w0["ann_return_geo"] * 100],
        mode="markers+text",
        name="Current (w=0)",
        marker=dict(symbol="star", size=14, color=_BLUE),
        text=["Current"],
        textposition="top right",
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Annualised Vol (%)",
        yaxis_title="Annualised Return (%)",
        **_base_layout(),
    )
    return fig


# ── Contribution to correlation bar chart ──────────────────────────────────────


def contribution_to_corr_chart(
    cvc: pd.DataFrame,
    title: str = "Contribution to Correlation (candidate vs holdings)",
) -> go.Figure:
    """Horizontal bar chart of contribution_to_corr per holding."""
    if cvc.empty or "contribution_to_corr" not in cvc.columns:
        return go.Figure()

    sorted_df = cvc.sort_values("contribution_to_corr")
    colors = [_RED if v > 0 else _GREEN for v in sorted_df["contribution_to_corr"]]

    fig = go.Figure(go.Bar(
        x=sorted_df["contribution_to_corr"],
        y=sorted_df.index.tolist(),
        orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Contribution to Correlation",
        **_base_layout(height=max(300, 30 * len(sorted_df))),
    )
    return fig
