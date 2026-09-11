"""
What-if simulator: proposed allocation and portfolio-level impact.

Three funding modes (see :class:`~config.settings.Funding`):

PRO_RATA
    Sell existing holdings proportionally to fund the candidate.  Portfolio
    value is unchanged; holding *ratios* are preserved.

IDLE_CASH
    Spend existing account cash.  Portfolio value is unchanged; the CASH
    pseudo-column's weight falls by exactly ``w_candidate``.  Requires a
    ``CASH`` column in the returns matrix earning ``daily_rf`` each day.
    Without the explicit CASH column this mode is mathematically identical
    to PRO_RATA, which is a silent modelling error — hence it is built
    explicitly.

NEW_CASH
    External deposit of ``amount`` dollars (or target weight implies amount).
    ``V_after = V + amount``; all holding weights are diluted.

The ``trades`` DataFrame in :class:`ProposedAllocation` is **display-only**.
It is captioned ``"THIS PLACES NO ORDERS"`` in the UI and never passed to any
IBKR function.

``sweep`` returns the before/after metrics over a weight grid so the UI can
plot the risk/return curve.  The in-sample Sharpe-maximising weight is
labelled ``"overfit; not advice"``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from src.analytics.returns import (
    ann_return,
    ann_vol,
    daily_rf,
    portfolio_return_series,
)
from src.analytics.risk_metrics import (
    cov_matrix,
    cvar_historical,
    max_drawdown,
    mctr,
    portfolio_vol,
    sharpe,
    sortino,
    var_historical,
)


# ── Funding modes enum-string ─────────────────────────────────────────────────

FundingMode = Literal["pro_rata", "idle_cash", "new_cash"]


# ── Return types ──────────────────────────────────────────────────────────────


@dataclass
class ProposedAllocation:
    """Result of :func:`proposed_weights`.

    ``trades`` is **display-only** — it describes what you *would* trade to
    reach ``weights_after``.  No orders are placed.
    """

    weights_before: pd.Series
    """Current portfolio weights (indexed by symbol, sums to 1)."""

    weights_after: pd.Series
    """Proposed portfolio weights including the candidate (sums to 1)."""

    candidate: str
    """Candidate symbol."""

    candidate_weight: float
    """Candidate weight in the proposed portfolio."""

    funding: FundingMode
    """Funding mode used."""

    portfolio_value: float
    """Current portfolio NAV (dollars)."""

    cash_change: float
    """Change in account cash (negative = spending cash; 0 for NEW_CASH)."""

    trades: pd.DataFrame
    """
    Display-only trades table — captioned "THIS PLACES NO ORDERS" in the UI.

    Columns: ``[symbol, weight_before, weight_after, delta_weight, delta_value]``.
    """

    warnings: list[str]
    """Human-readable warnings (e.g. candidate already in portfolio)."""


@dataclass
class MetricSet:
    """A bundle of risk/return metrics for one portfolio state."""

    ann_return_geo: float
    ann_return_arith: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    var_99: float
    cvar_99: float
    var_95_dollars: float
    cvar_95_dollars: float
    best_day: float
    worst_day: float
    skew: float
    excess_kurtosis: float
    corr_to_benchmark: float
    beta_to_benchmark: float
    n_obs: int

    def to_series(self, name: str = "value") -> pd.Series:
        return pd.Series(
            {
                "ann_return_geo": self.ann_return_geo,
                "ann_return_arith": self.ann_return_arith,
                "ann_vol": self.ann_vol,
                "sharpe": self.sharpe,
                "sortino": self.sortino,
                "max_drawdown": self.max_drawdown,
                "var_95": self.var_95,
                "cvar_95": self.cvar_95,
                "var_99": self.var_99,
                "cvar_99": self.cvar_99,
                "var_95_dollars": self.var_95_dollars,
                "cvar_95_dollars": self.cvar_95_dollars,
                "best_day": self.best_day,
                "worst_day": self.worst_day,
                "skew": self.skew,
                "excess_kurtosis": self.excess_kurtosis,
                "corr_to_benchmark": self.corr_to_benchmark,
                "beta_to_benchmark": self.beta_to_benchmark,
                "n_obs": self.n_obs,
            },
            name=name,
        )


_METRIC_UNITS: dict[str, str] = {
    "ann_return_geo": "pct",
    "ann_return_arith": "pct",
    "ann_vol": "pct",
    "sharpe": "ratio",
    "sortino": "ratio",
    "max_drawdown": "pct",
    "var_95": "pct",
    "cvar_95": "pct",
    "var_99": "pct",
    "cvar_99": "pct",
    "var_95_dollars": "usd",
    "cvar_95_dollars": "usd",
    "best_day": "pct",
    "worst_day": "pct",
    "skew": "ratio",
    "excess_kurtosis": "ratio",
    "corr_to_benchmark": "ratio",
    "beta_to_benchmark": "ratio",
    "n_obs": "count",
}


@dataclass
class SimulationResult:
    """Before/after/delta metrics for a proposed allocation."""

    before: MetricSet
    after: MetricSet
    allocation: ProposedAllocation

    series_before: pd.Series
    """Daily portfolio returns before the candidate is added."""

    series_after: pd.Series
    """Daily portfolio returns after the candidate is added."""

    mctr_before: pd.DataFrame | None
    """MCTR table before (None if portfolio_vol == 0)."""

    mctr_after: pd.DataFrame | None
    """MCTR table after."""

    def to_frame(self) -> pd.DataFrame:
        """Return a before/after/delta table with units.

        Columns: ``[before, after, delta, unit]``.
        Index: metric name.
        """
        b = self.before.to_series("before")
        a = self.after.to_series("after")
        delta = a - b
        units = pd.Series(_METRIC_UNITS, name="unit")

        df = pd.concat([b, a, delta, units], axis=1)
        df.columns = pd.Index(["before", "after", "delta", "unit"])
        return df


# ── proposed_weights ──────────────────────────────────────────────────────────


def proposed_weights(
    current_weights: pd.Series,
    candidate: str,
    *,
    portfolio_value: float,
    amount: float | None = None,
    target_weight: float | None = None,
    funding: FundingMode = "pro_rata",
    cash_weight: float = 0.0,
) -> ProposedAllocation:
    """Compute proposed weights after adding the candidate.

    Exactly one of ``amount`` / ``target_weight`` must be supplied.

    Args:
        current_weights: Current portfolio weights (indexed by symbol).
        candidate: Ticker symbol to add.  If already in ``current_weights``,
            a warning is issued and the existing weight is replaced.
        portfolio_value: Current portfolio NAV in dollars.
        amount: Dollar amount to invest in the candidate.
        target_weight: Target weight for the candidate (0 < t < 1).
        funding: How to fund the candidate position.
        cash_weight: Current weight of cash in the portfolio (for IDLE_CASH).
            Must be present as ``"CASH"`` in the returns matrix when funding
            is ``"idle_cash"``.

    Returns:
        :class:`ProposedAllocation`.
    """
    _warns: list[str] = []

    # Validate inputs
    if (amount is None) == (target_weight is None):
        raise ValueError("Exactly one of 'amount' or 'target_weight' must be provided.")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive.")

    # Derive candidate weight
    if amount is not None:
        if amount < 0:
            raise ValueError("amount must be non-negative.")
        if funding == "new_cash":
            w_c = amount / (portfolio_value + amount)
        else:
            w_c = amount / portfolio_value
    else:
        assert target_weight is not None
        if not (0 < target_weight < 1):
            raise ValueError("target_weight must be in (0, 1).")
        w_c = float(target_weight)
        if funding == "new_cash":
            amount = portfolio_value * w_c / (1.0 - w_c)
        else:
            amount = portfolio_value * w_c

    if candidate in current_weights.index:
        _warns.append(
            f"Candidate '{candidate}' is already in the portfolio with weight "
            f"{current_weights[candidate]:.2%}.  Replacing with target weight {w_c:.2%}."
        )

    # Build weights_after by funding mode
    if funding == "pro_rata":
        w_after = _pro_rata(current_weights, candidate, w_c)
        cash_change = 0.0
        v_after = portfolio_value

    elif funding == "idle_cash":
        if cash_weight < w_c - 1e-9:
            _warns.append(
                f"Cash weight {cash_weight:.2%} < candidate weight {w_c:.2%}. "
                "Falling back to pro-rata funding for the shortfall."
            )
        w_after = _idle_cash(current_weights, candidate, w_c, cash_weight)
        cash_change = -portfolio_value * w_c
        v_after = portfolio_value

    elif funding == "new_cash":
        assert amount is not None
        w_after = _new_cash(current_weights, candidate, w_c, portfolio_value, amount)
        cash_change = 0.0
        v_after = portfolio_value + amount

    else:
        raise ValueError(f"Unknown funding mode: {funding!r}")

    # Normalise (defensive: should already sum to 1)
    total = w_after.sum()
    if abs(total - 1.0) > 1e-9:
        w_after = w_after / total

    # Build trades table (display-only)
    all_symbols = sorted(set(w_after.index) | set(current_weights.index))
    before_aligned = current_weights.reindex(all_symbols).fillna(0.0)
    after_aligned = w_after.reindex(all_symbols).fillna(0.0)
    delta_w = after_aligned - before_aligned
    delta_v = delta_w * v_after

    trades = pd.DataFrame(
        {
            "symbol": all_symbols,
            "weight_before": before_aligned.values,
            "weight_after": after_aligned.values,
            "delta_weight": delta_w.values,
            "delta_value": delta_v.values,
        }
    )

    return ProposedAllocation(
        weights_before=current_weights,
        weights_after=w_after,
        candidate=candidate,
        candidate_weight=float(w_after.get(candidate, w_c)),
        funding=funding,
        portfolio_value=portfolio_value,
        cash_change=cash_change,
        trades=trades,
        warnings=_warns,
    )


def _pro_rata(current: pd.Series, candidate: str, w_c: float) -> pd.Series:
    """Pro-rata funding: scale down all current holdings proportionally."""
    # Remove candidate if already present
    base = current.drop(index=candidate, errors="ignore").copy()
    base_total = base.sum()
    if base_total <= 0:
        raise ValueError("Portfolio has no non-candidate holdings to scale.")
    # Scale existing holdings down by (1 - w_c)
    scaled = base * (1.0 - w_c) / base_total
    result = pd.concat([scaled, pd.Series({candidate: w_c})])
    return result


def _idle_cash(
    current: pd.Series,
    candidate: str,
    w_c: float,
    cash_weight: float,
) -> pd.Series:
    """Idle-cash funding: spend CASH weight on the candidate."""
    base = current.drop(index=candidate, errors="ignore").copy()
    # Reduce CASH column by w_c (or as much as available)
    actually_spent = min(w_c, max(cash_weight, 0.0))
    shortfall = w_c - actually_spent

    if "CASH" in base.index:
        base["CASH"] = max(0.0, base["CASH"] - actually_spent)
    if shortfall > 1e-9:
        # Fallback: pro-rata for the shortfall from non-cash holdings
        non_cash = base.drop(index="CASH", errors="ignore")
        nc_total = non_cash.sum()
        if nc_total > 0:
            for sym in non_cash.index:
                base[sym] = base[sym] * (1.0 - shortfall / nc_total)

    result = pd.concat([base, pd.Series({candidate: w_c})])
    total = result.sum()
    return result / total


def _new_cash(
    current: pd.Series,
    candidate: str,
    w_c: float,
    portfolio_value: float,
    amount: float,
) -> pd.Series:
    """New-cash funding: external deposit dilutes all existing weights."""
    v_after = portfolio_value + amount
    # Existing holdings' dollar values are unchanged; new weight = old_value / v_after
    base = current.drop(index=candidate, errors="ignore").copy()
    scaled = base * portfolio_value / v_after
    result = pd.concat([scaled, pd.Series({candidate: w_c})])
    return result


# ── Metric computation helper ─────────────────────────────────────────────────


def _compute_metrics(
    r_p: pd.Series,
    r_bench: pd.Series,
    weights: pd.Series,
    returns_frame: pd.DataFrame,
    *,
    rf_annual: float,
    portfolio_value: float,
    var_levels: tuple[float, float] = (0.95, 0.99),
    rebalance: str = "fixed",
    shrinkage: str | None = None,
) -> tuple[MetricSet, pd.DataFrame | None]:
    """Compute MetricSet and MCTR for one portfolio configuration."""
    from scipy.stats import skew, kurtosis

    n = len(r_p)

    ann_r_geo = ann_return(r_p, method="geometric")
    ann_r_arith = ann_return(r_p, method="arithmetic")
    vol = ann_vol(r_p)
    sr = sharpe(r_p, rf_annual=rf_annual)
    sor = sortino(r_p, mar_annual=rf_annual)
    dd_stats = max_drawdown(r_p)

    lvl1, lvl2 = var_levels
    v95 = var_historical(r_p, level=lvl1)
    cv95 = cvar_historical(r_p, level=lvl1)
    v99 = var_historical(r_p, level=lvl2)
    cv99 = cvar_historical(r_p, level=lvl2)

    v95_usd = v95 * portfolio_value
    cv95_usd = cv95 * portfolio_value

    best = float(r_p.max())
    worst = float(r_p.min())
    skewness = float(skew(r_p.to_numpy()))
    kurt = float(kurtosis(r_p.to_numpy(), fisher=True))  # excess

    # Correlation and beta to benchmark
    df = pd.concat([r_p, r_bench], axis=1).dropna()
    var_b = float(df.iloc[:, 1].var(ddof=1)) if len(df) >= 2 else 0.0
    if len(df) >= 2 and var_b > 0:
        corr_bench = float(df.iloc[:, 0].corr(df.iloc[:, 1]))
        beta_bench = float(df.iloc[:, 0].cov(df.iloc[:, 1]) / var_b)
    else:
        corr_bench = float("nan")
        beta_bench = float("nan")

    metrics = MetricSet(
        ann_return_geo=ann_r_geo,
        ann_return_arith=ann_r_arith,
        ann_vol=vol,
        sharpe=sr,
        sortino=sor,
        max_drawdown=float(dd_stats.max_drawdown),
        var_95=v95,
        cvar_95=cv95,
        var_99=v99,
        cvar_99=cv99,
        var_95_dollars=v95_usd,
        cvar_95_dollars=cv95_usd,
        best_day=best,
        worst_day=worst,
        skew=skewness,
        excess_kurtosis=kurt,
        corr_to_benchmark=corr_bench,
        beta_to_benchmark=beta_bench,
        n_obs=n,
    )

    # MCTR
    mctr_df: pd.DataFrame | None = None
    try:
        cols = [c for c in weights.index if c in returns_frame.columns]
        if cols and len(returns_frame) >= 2:
            cov = cov_matrix(returns_frame[cols], shrinkage=shrinkage)
            w_aligned = weights.reindex(cols).fillna(0.0)
            mctr_df = mctr(w_aligned, cov)
    except (ValueError, np.linalg.LinAlgError):
        mctr_df = None

    return metrics, mctr_df


# ── simulate ──────────────────────────────────────────────────────────────────


def simulate(
    returns: pd.DataFrame,
    allocation: ProposedAllocation,
    *,
    rf_annual: float = 0.04,
    var_levels: tuple[float, float] = (0.95, 0.99),
    rebalance: str = "fixed",
    shrinkage: str | None = None,
    benchmark: pd.Series | None = None,
) -> SimulationResult:
    """Compute before/after/delta metrics for a proposed allocation.

    Args:
        returns: NaN-free returns frame including the candidate column.
        allocation: Output of :func:`proposed_weights`.
        rf_annual: Annual risk-free rate.
        var_levels: Confidence levels for VaR/CVaR.
        rebalance: ``"fixed"`` (FIXED-weight) or ``"drift"`` (buy-and-hold).
        shrinkage: Covariance shrinkage mode.
        benchmark: Benchmark return series; defaults to an all-zeros series if
            not provided (so corr_to_benchmark = NaN gracefully).

    Returns:
        :class:`SimulationResult` with before/after/delta.
    """
    cand = allocation.candidate
    w_before = allocation.weights_before.reindex(returns.columns).fillna(0.0)
    w_after = allocation.weights_after.reindex(returns.columns).fillna(0.0)

    if benchmark is None:
        benchmark = pd.Series(0.0, index=returns.index, name="BENCH")

    r_before = portfolio_return_series(returns, w_before, mode=rebalance, name="BEFORE")
    r_after = portfolio_return_series(returns, w_after, mode=rebalance, name="AFTER")

    pv = allocation.portfolio_value
    m_before, mctr_before = _compute_metrics(
        r_before, benchmark, w_before, returns,
        rf_annual=rf_annual, portfolio_value=pv,
        var_levels=var_levels, rebalance=rebalance, shrinkage=shrinkage,
    )
    m_after, mctr_after = _compute_metrics(
        r_after, benchmark, w_after, returns,
        rf_annual=rf_annual, portfolio_value=pv,
        var_levels=var_levels, rebalance=rebalance, shrinkage=shrinkage,
    )

    return SimulationResult(
        before=m_before,
        after=m_after,
        allocation=allocation,
        series_before=r_before,
        series_after=r_after,
        mctr_before=mctr_before,
        mctr_after=mctr_after,
    )


# ── sweep ─────────────────────────────────────────────────────────────────────


def sweep(
    returns: pd.DataFrame,
    current_weights: pd.Series,
    candidate: str,
    *,
    rf_annual: float = 0.04,
    portfolio_value: float = 1_000_000.0,
    funding: FundingMode = "pro_rata",
    grid: np.ndarray | None = None,
    rebalance: str = "fixed",
    shrinkage: str | None = None,
    benchmark: pd.Series | None = None,
    var_levels: tuple[float, float] = (0.95, 0.99),
) -> pd.DataFrame:
    """Sweep the candidate weight from 0 to ~50% and compute metrics at each point.

    .. warning::
        The in-sample Sharpe-maximising weight is labelled ``"overfit; not advice"``
        in the UI.  Do not present this as a portfolio recommendation.

    Args:
        returns: NaN-free returns frame including the candidate column.
        current_weights: Current portfolio weights.
        candidate: Candidate symbol.
        rf_annual: Annual risk-free rate.
        portfolio_value: Portfolio NAV.
        funding: Funding mode.
        grid: Weight grid (default ``np.arange(0, 0.51, 0.01)``).
        rebalance: ``"fixed"`` or ``"drift"``.
        shrinkage: Covariance shrinkage.
        benchmark: Benchmark return series.
        var_levels: VaR confidence levels.

    Returns:
        DataFrame, index = candidate_weight, columns = all MetricSet fields
        plus a ``is_no_harm`` column (True where ``sharpe_after >= sharpe_w0``).
    """
    if grid is None:
        grid = np.arange(0, 0.51, 0.01)

    if benchmark is None:
        benchmark = pd.Series(0.0, index=returns.index, name="BENCH")

    rows: list[dict] = []
    sharpe_at_zero: float | None = None

    for w_c in grid:
        if abs(w_c) < 1e-9:
            # Zero candidate weight = current portfolio
            w_b = current_weights.reindex(returns.columns).fillna(0.0)
            r_p = portfolio_return_series(returns, w_b, mode=rebalance)
            sr = sharpe(r_p, rf_annual=rf_annual)
            vol = ann_vol(r_p)
            ann_r = ann_return(r_p, method="geometric")
            if sharpe_at_zero is None:
                sharpe_at_zero = sr
            rows.append({
                "candidate_weight": 0.0,
                "ann_return": ann_r,
                "ann_vol": vol,
                "sharpe": sr,
                "max_drawdown": float(max_drawdown(r_p).max_drawdown),
                "var_95": var_historical(r_p, level=var_levels[0]),
                "cvar_95": cvar_historical(r_p, level=var_levels[0]),
            })
            continue

        try:
            alloc = proposed_weights(
                current_weights,
                candidate,
                portfolio_value=portfolio_value,
                target_weight=float(w_c),
                funding=funding,
                cash_weight=float(current_weights.get("CASH", 0.0)),
            )
        except (ValueError, KeyError):
            continue

        w_after = alloc.weights_after.reindex(returns.columns).fillna(0.0)
        r_p = portfolio_return_series(returns, w_after, mode=rebalance)
        sr = sharpe(r_p, rf_annual=rf_annual)
        vol = ann_vol(r_p)
        ann_r = ann_return(r_p, method="geometric")
        rows.append({
            "candidate_weight": float(w_c),
            "ann_return": ann_r,
            "ann_vol": vol,
            "sharpe": sr,
            "max_drawdown": float(max_drawdown(r_p).max_drawdown),
            "var_95": var_historical(r_p, level=var_levels[0]),
            "cvar_95": cvar_historical(r_p, level=var_levels[0]),
        })

    df = pd.DataFrame(rows).set_index("candidate_weight")

    if sharpe_at_zero is not None and not math.isnan(sharpe_at_zero):
        df["is_no_harm"] = df["sharpe"] >= sharpe_at_zero
    else:
        df["is_no_harm"] = False

    return df
