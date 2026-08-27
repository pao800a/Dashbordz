"""
UI helper functions: metric cards, interpret() one-liners, formatting.

All pure functions — no Streamlit imports at module level so this file
is importable in tests without a running Streamlit server.
"""

from __future__ import annotations

import math
from typing import Any


# ── Metric formatting ──────────────────────────────────────────────────────────


def fmt_pct(v: float, decimals: int = 1) -> str:
    """Format a float as a percentage string."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v * 100:.{decimals}f}%"


def fmt_ratio(v: float, decimals: int = 2) -> str:
    """Format a float ratio."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{decimals}f}"


def fmt_dollars(v: float) -> str:
    """Format a float as a dollar value."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if abs(v) >= 1_000_000:
        return f"${v/1_000_000:.2f}M"
    if abs(v) >= 1_000:
        return f"${v/1_000:.1f}K"
    return f"${v:.2f}"


def fmt_metric(value: float, unit: str) -> str:
    """Format a metric value based on its unit type."""
    if unit == "pct":
        return fmt_pct(value)
    if unit == "ratio":
        return fmt_ratio(value)
    if unit == "usd":
        return fmt_dollars(value)
    if unit == "count":
        return f"{int(value)}"
    return fmt_ratio(value)


# ── interpret() — plain-English one-liners ────────────────────────────────────


def interpret(metric: str, value: float, **kwargs: Any) -> str:
    """Return a one-sentence plain-English interpretation of a metric.

    Args:
        metric: Metric name (e.g. ``"beta"``, ``"correlation"``, ``"sharpe"``).
        value: The numeric metric value.
        **kwargs: Extra context (e.g. ``t_stat``, ``ci_low``, ``ci_high``).

    Returns:
        A short sentence describing the metric in plain English.
    """
    if math.isnan(value):
        return "Insufficient data to compute this metric."

    if metric == "correlation":
        ci_low  = kwargs.get("ci_low")
        ci_high = kwargs.get("ci_high")
        direction = "positively" if value > 0 else "negatively"
        strength = _corr_strength(abs(value))
        base = f"Correlation {value:+.2f} — {strength} {direction} correlated with your portfolio."
        if ci_low is not None and ci_high is not None:
            return base + f" 95% CI [{ci_low:.2f}, {ci_high:.2f}]."
        return base

    if metric == "beta":
        direction = "more" if value > 1 else ("less" if value < 1 else "equally")
        return f"Beta {value:.2f} — moves ~{abs(value)*100:.0f}% {direction} than your portfolio on an average day."

    if metric == "alpha":
        t = kwargs.get("t_stat")
        sign = "above" if value > 0 else "below"
        base = f"Alpha {value*100:.2f}% p.a. {sign} what its beta exposure predicts."
        if t is not None:
            base += f" t={t:.2f} — {'statistically indistinguishable from zero' if abs(t) < 2 else 'statistically significant'}."
        return base

    if metric == "appraisal_ratio":
        if abs(value) < 0.2:
            quality = "weak — the risk-adjusted alpha is modest."
        elif abs(value) < 0.5:
            quality = "moderate — worth investigating further."
        else:
            quality = "strong — the asset adds meaningful risk-adjusted return."
        return f"Appraisal ratio {value:.2f}: {quality}"

    if metric == "sharpe":
        if value < 0:
            return f"Sharpe {value:.2f} — negative; the asset earns below the risk-free rate per unit of risk."
        if value < 0.5:
            return f"Sharpe {value:.2f} — below average (benchmark target ~0.5–0.8)."
        if value < 1.0:
            return f"Sharpe {value:.2f} — reasonable risk-adjusted return."
        return f"Sharpe {value:.2f} — strong risk-adjusted return."

    if metric == "max_drawdown":
        return f"Maximum drawdown {value*100:.1f}% — the worst peak-to-trough decline over the period."

    if metric == "downside_beta":
        direction = "amplifies" if value > 1 else ("hedges" if value < 0 else "tracks")
        return (
            f"Downside beta {value:.2f} — on your worst days, "
            f"the candidate {direction} portfolio losses."
        )

    if metric == "asymmetry":
        if value > 0.3:
            return f"Asymmetry {value:.2f} — amplifies losses and hedges gains (poor diversifier)."
        if value < -0.3:
            return f"Asymmetry {value:.2f} — cushions losses and participates in gains (good diversifier)."
        return f"Asymmetry {value:.2f} — roughly symmetric beta up/down."

    if metric == "jaccard":
        if value > 0.5:
            return f"Drawdown overlap {value:.2f} — high; both tend to be in drawdown at the same time."
        if value > 0.2:
            return f"Drawdown overlap {value:.2f} — moderate; some co-drawdown risk."
        return f"Drawdown overlap {value:.2f} — low; tends to be up when the portfolio is down."

    if metric == "var_95":
        return f"95% VaR {value*100:.1f}% — on a bad day (1-in-20), expect to lose at least this much."

    # Fallback
    return f"{metric}: {value:.4f}"


def _corr_strength(rho: float) -> str:
    if rho >= 0.7:
        return "strongly"
    if rho >= 0.4:
        return "moderately"
    if rho >= 0.2:
        return "weakly"
    return "very weakly"


# ── Metric delta styling ───────────────────────────────────────────────────────


def delta_arrow(delta: float, higher_is_better: bool = True) -> str:
    """Return an arrow emoji indicating the direction and desirability of a delta."""
    if abs(delta) < 1e-9:
        return "→"
    if delta > 0:
        return "↑" if higher_is_better else "↓"
    return "↓" if higher_is_better else "↑"


# ── Connection status ──────────────────────────────────────────────────────────


def connection_badge(info: Any) -> str:
    """Return an HTML badge string for the connection info."""
    if info is None:
        return "● Not connected"
    if info.backend == "mock":
        return "● MOCK MODE"
    if info.is_paper:
        return "● PAPER"
    return "● LIVE ACCOUNT"


def connection_pill_text(info: Any) -> str:
    """Return a multi-line status string for the sidebar connection panel."""
    if info is None:
        return "Not connected"
    lines = [
        f"Backend: {info.backend} {info.backend_version}",
        f"Host: {info.host}:{info.port}",
        f"Server: {info.server_version}",
        f"Account(s): {', '.join(info.accounts) or '—'}",
    ]
    return "\n".join(lines)
