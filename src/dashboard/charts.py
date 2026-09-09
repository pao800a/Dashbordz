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
    portfolio: pd.Series,
    candidate: pd.Series | None = None,
    benchmark: pd.Series | None = None,
    candidate_label: str = "Candidate",
    title: str = "Cumulative Return",
) -> go.Figure:
    """Line chart of cumulative total return.

    portfolio: position-weighted daily returns (shares × prices)
    candidate: standalone daily returns for the candidate ticker
    benchmark: daily returns for the benchmark index
    """
    fig = go.Figure()

    def _cumret(r: pd.Series) -> pd.Series:
        return (1 + r).cumprod() - 1

    fig.add_trace(go.Scatter(
        x=portfolio.index,
        y=_cumret(portfolio) * 100,
        name="Portfolio",
        line=dict(color=_BLUE, width=2),
    ))

    if candidate is not None:
        fig.add_trace(go.Scatter(
            x=candidate.index,
            y=_cumret(candidate) * 100,
            name=candidate_label,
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
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        showlegend=True,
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


def _treemap_color(w: float, w_min: float, w_max: float) -> str:
    """Per-cell colour for the weights treemap.

    In-range [w_min, w_max]: blue shades.
    Out-of-range: red shades — pink near the boundary, dark red far from it.
    """
    _PINK     = (255, 180, 180)
    _DARK_RED = (139,   0,   0)
    _LT_BLUE  = (173, 216, 230)
    _MD_BLUE  = ( 70, 130, 180)

    if w < w_min:
        t = max(0.0, w / w_min)          # 0 at w=0 (darkest), 1 at boundary
        lo, hi = _DARK_RED, _PINK
    elif w > w_max:
        t = max(0.0, 1.0 - (w - w_max) / w_max)  # 1 at boundary (pink), 0 far above
        lo, hi = _DARK_RED, _PINK
    else:
        t = (w - w_min) / (w_max - w_min)  # 0 = light blue, 1 = mid blue
        lo, hi = _LT_BLUE, _MD_BLUE

    r = int(lo[0] + t * (hi[0] - lo[0]))
    g = int(lo[1] + t * (hi[1] - lo[1]))
    b = int(lo[2] + t * (hi[2] - lo[2]))
    return f"rgb({r},{g},{b})"


def weights_treemap(
    weights: pd.Series,
    title: str = "Portfolio Weights",
    w_min: float = 0.02,
    w_max: float = 0.055,
) -> go.Figure:
    """Treemap of portfolio weights.

    Cells within [w_min, w_max] are shown in blue.
    Cells outside that range (too small or too large) are shown in red shades —
    pink near the boundary, dark red when far from the healthy range.
    """
    pos = weights[weights > 0]
    colors = [_treemap_color(float(w), w_min, w_max) for w in pos]
    fig = go.Figure(go.Treemap(
        labels=pos.index.tolist(),
        parents=[""] * len(pos),
        values=(pos * 100).round(2).tolist(),
        texttemplate="%{label}<br>%{value:.1f}%",
        marker=dict(colors=colors),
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
        xaxis=dict(tickangle=-45, automargin=True),
        yaxis=dict(automargin=True),
        **_base_layout(height=max(500, 35 * len(labels) + 120)),
    )
    return fig


# ── Rolling correlation ────────────────────────────────────────────────────────


def rolling_correlation_chart(
    rolling_corr: pd.Series,
    window: int = 63,
    title: str = "Rolling Correlation (63-day)",
) -> go.Figure:
    """Line chart of rolling correlation between candidate and portfolio."""
    rolling_corr = rolling_corr.dropna()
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
    n = max(len(mctr_before), len(mctr_after) if mctr_after is not None else 0)
    fig.update_layout(
        title=title,
        yaxis_title="MCTR (% of portfolio vol)",
        xaxis=dict(tickangle=-45, automargin=True),
        barmode="group",
        **_base_layout(height=max(400, 30 * n + 150)),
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
            y=no_harm["ann_return"] * 100,
            mode="lines",
            name="No-harm range",
            line=dict(color=_GREEN, width=4),
        ))

    # Full sweep path
    fig.add_trace(go.Scatter(
        x=sweep_df["ann_vol"] * 100,
        y=sweep_df["ann_return"] * 100,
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
        y=[w0["ann_return"] * 100],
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
        **_base_layout(height=max(300, 32 * len(sorted_df) + 80)),
    )
    return fig


# ── Internal correlation bar chart ─────────────────────────────────────────────


def internal_correlation_chart(
    internal_corr: pd.Series,
    title: str = "Internal Correlation (mean |ρ| with other portfolio assets)",
) -> go.Figure:
    """Horizontal bar chart of mean absolute pairwise correlation per asset.

    Green = diversifying (low avg |ρ|), red = redundant (high avg |ρ|).
    """
    sorted_s = internal_corr.sort_values(ascending=True)
    colors = [
        _RED if v > 0.65 else _ORANGE if v > 0.40 else _GREEN
        for v in sorted_s
    ]
    fig = go.Figure(go.Bar(
        x=sorted_s.values,
        y=sorted_s.index.tolist(),
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in sorted_s.values],
        textposition="outside",
    ))
    fig.update_layout(
        title=title,
        xaxis=dict(title="Mean |ρ|", range=[0.0, 1.05]),
        **_base_layout(height=max(300, 32 * len(sorted_s) + 80)),
    )
    return fig


# ── Quarterly comparison bars ──────────────────────────────────────────────────


def quarterly_comparison_bars(
    candidate_vals: pd.Series,
    reference_vals: pd.Series | None = None,
    *,
    candidate_label: str = "Candidate",
    reference_label: str = "Reference",
    title: str = "Quarterly Comparison",
    y_title: str = "",
    pct: bool = False,
    zero_line: bool = True,
) -> go.Figure:
    """Quarterly metric bar chart.

    Single series (reference_vals=None): bars green/red by sign.
    Grouped: candidate=orange, reference=blue.
    pct=True multiplies values by 100 for fractional metrics shown as %.
    """
    scale = 100.0 if pct else 1.0
    fig = go.Figure()

    if reference_vals is None:
        quarters = candidate_vals.index.tolist()
        colors = [_GREEN if float(v) >= 0 else _RED for v in candidate_vals.fillna(0)]
        fig.add_trace(go.Bar(
            x=quarters,
            y=(candidate_vals * scale).tolist(),
            name=candidate_label,
            marker_color=colors,
        ))
        barmode = "relative"
    else:
        all_q = sorted(set(candidate_vals.index) | set(reference_vals.index))
        c = candidate_vals.reindex(all_q) * scale
        r = reference_vals.reindex(all_q) * scale
        fig.add_trace(go.Bar(x=all_q, y=c.tolist(), name=candidate_label, marker_color=_ORANGE))
        fig.add_trace(go.Bar(x=all_q, y=r.tolist(), name=reference_label, marker_color=_BLUE))
        barmode = "group"

    if zero_line:
        fig.add_hline(y=0, line=dict(color=_GREY, dash="dash", width=1))

    fig.update_layout(
        title=title,
        yaxis_title=y_title,
        xaxis=dict(tickangle=-45, automargin=True),
        barmode=barmode,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        **_base_layout(),
    )
    return fig


# ── Technicals chart ───────────────────────────────────────────────────────────


def technicals_chart(
    prices: pd.Series,
    *,
    candidate_label: str = "Price",
    title: str = "Technical Analysis",
) -> go.Figure:
    """Price with 20/50/200-day EMAs, Bollinger Bands (20-day, 2σ), and cross markers."""
    prices = prices.dropna().sort_index()
    if len(prices) < 5:
        return go.Figure()

    ema20 = prices.ewm(span=20, adjust=False).mean()
    ema50 = prices.ewm(span=50, adjust=False).mean()
    ema200 = prices.ewm(span=200, adjust=False).mean()

    sma20 = prices.rolling(20).mean()
    std20 = prices.rolling(20).std(ddof=1)
    bb_up = (sma20 + 2 * std20).dropna()
    bb_dn = (sma20 - 2 * std20).dropna()

    diff = ema50 - ema200
    prev = diff.shift(1)
    gold_idx = diff.index[(prev.fillna(0) <= 0) & (diff > 0)]
    death_idx = diff.index[(prev.fillna(0) >= 0) & (diff < 0)]

    fig = go.Figure()

    # Bollinger band fill: upper first, then lower with fill="tonexty"
    fig.add_trace(go.Scatter(
        x=bb_up.index.tolist(), y=bb_up.values.tolist(),
        name="BB Upper (2σ)",
        line=dict(color="rgba(100,160,255,0.7)", width=1, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=bb_dn.index.tolist(), y=bb_dn.values.tolist(),
        name="BB Lower (2σ)",
        fill="tonexty",
        fillcolor="rgba(100,160,255,0.08)",
        line=dict(color="rgba(100,160,255,0.7)", width=1, dash="dot"),
    ))

    # Price (added after BB so it renders on top)
    fig.add_trace(go.Scatter(
        x=prices.index.tolist(), y=prices.values.tolist(),
        name=candidate_label,
        line=dict(color="#e8e8e8", width=2),
    ))

    # EMAs
    fig.add_trace(go.Scatter(
        x=ema20.index.tolist(), y=ema20.values.tolist(),
        name="EMA 20", line=dict(color=_GREEN, width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=ema50.index.tolist(), y=ema50.values.tolist(),
        name="EMA 50", line=dict(color=_ORANGE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=ema200.index.tolist(), y=ema200.values.tolist(),
        name="EMA 200", line=dict(color=_RED, width=2.5),
    ))

    if len(gold_idx):
        fig.add_trace(go.Scatter(
            x=gold_idx.tolist(),
            y=ema50.loc[gold_idx].values.tolist(),
            mode="markers",
            name="Golden Cross",
            marker=dict(symbol="star", size=16, color="gold",
                        line=dict(color="#b8860b", width=1)),
        ))
    if len(death_idx):
        fig.add_trace(go.Scatter(
            x=death_idx.tolist(),
            y=ema50.loc[death_idx].values.tolist(),
            mode="markers",
            name="Death Cross",
            marker=dict(symbol="x", size=14, color=_RED,
                        line=dict(color="#8b0000", width=2)),
        ))

    fig.update_layout(
        title=title,
        yaxis_title="Price",
        xaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        **_base_layout(),
    )
    return fig
