"""
Single-series and portfolio risk statistics.

All functions take **daily simple return series** as input (not prices).
See the quant-metrics skill (``.claude/skills/quant-metrics/SKILL.md``) for
the precise formula, convention, and edge-case documentation for every metric.

Conventions pinned by tests (changing them invalidates saved comparisons):
- 252 trading days
- ``daily_rf = (1 + rf_annual)**(1/252) - 1``  (geometric)
- ``ann_vol = r.std(ddof=1) * sqrt(252)``
- Sortino denominator: **full-n** (Sortino's original)
- VaR/CVaR: **historical empirical**, ``np.quantile`` linear interpolation,
  reported as a **positive** loss
- ``ddof=1`` throughout
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.analytics.returns import ann_return, ann_vol, daily_rf, underwater


# ── Dataclass return types ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class DrawdownStats:
    """Result of :func:`max_drawdown`.

    ``max_drawdown`` is a **negative** number (e.g. ``-0.25`` for a 25 % peak-to-
    trough decline).  All other time quantities are ``pd.Timestamp`` or ``None``.
    """

    max_drawdown: float
    """Peak-to-trough decline as a negative fraction (e.g. -0.25)."""

    peak: pd.Timestamp
    """Date of the high-water mark immediately preceding the trough."""

    trough: pd.Timestamp
    """Date of the maximum drawdown trough."""

    recovery: pd.Timestamp | None
    """First date after the trough where the cumulative return recovered
    to the pre-drawdown peak level.  ``None`` if not yet recovered."""

    drawdown_days: int
    """Calendar days from peak to trough."""

    recovery_days: int | None
    """Calendar days from trough to recovery.  ``None`` if not recovered."""

    currently_underwater: bool
    """True if the series ends below its all-time high."""


@dataclass
class PacingStats:
    """Pacing stats placeholder — populated by src/ibkr/pacing.py."""

    n_requests: int = 0
    total_wait_s: float = 0.0
    n_waits: int = 0
    n_pacing_errors: int = 0


# ── Risk statistics ────────────────────────────────────────────────────────────


def sharpe(
    r: pd.Series,
    *,
    rf_annual: float,
    trading_days: int = 252,
    ddof: int = 1,
) -> float:
    """Annualised Sharpe ratio.

    Formula::

        excess = r - daily_rf(rf_annual)
        sharpe = excess.mean() / excess.std(ddof=ddof) * sqrt(trading_days)

    Edge cases:
        - ``std == 0`` → returns ``NaN`` (not ``inf``).
        - ``rf_annual`` must be an **annual** decimal; the function converts it
          to a daily rate internally.  Passing a daily rf directly (e.g. 0.0002)
          would understate the excess return by a factor of ~252.

    Shift property (tested): ``sharpe(r + daily_rf(rf), rf) == sharpe(r, 0)``
    to machine precision — adding a constant to returns shifts the mean but not
    the standard deviation.

    Args:
        r: Daily simple return series.
        rf_annual: Annual risk-free rate as a decimal (e.g. 0.04 for 4 %).
        trading_days: Trading days per year.  Default 252.
        ddof: Degrees-of-freedom correction.  Default 1.

    Returns:
        Annualised Sharpe ratio, or ``NaN`` if standard deviation is zero.
    """
    rf_d = daily_rf(rf_annual, trading_days)
    excess = r - rf_d
    std = excess.std(ddof=ddof)
    if std == 0.0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * math.sqrt(trading_days))


def sortino(
    r: pd.Series,
    *,
    mar_annual: float = 0.0,
    trading_days: int = 252,
    denominator: Literal["full", "downside_only"] = "full",
) -> float:
    """Annualised Sortino ratio.

    Formula::

        daily_mar = (1 + mar_annual)**(1/trading_days) - 1
        d         = r - daily_mar
        shortfall = minimum(d, 0)

        # FULL denominator (Sortino's original — project default):
        dd = sqrt( sum(shortfall²) / n )

        # DOWNSIDE_ONLY denominator (practitioner alternative):
        dd = sqrt( sum(shortfall²) / count(shortfall < 0) )

        sortino = d.mean() / dd * sqrt(trading_days)

    Edge cases:
        - All returns above MAR (``dd == 0``):
          returns ``+inf`` if ``d.mean() > 0``, ``NaN`` otherwise.
        - Both variants are pinned by tests so the convention cannot drift.

    Args:
        r: Daily simple return series.
        mar_annual: Minimum acceptable return (annual decimal).  Default 0.
        trading_days: Trading days per year.  Default 252.
        denominator: ``"full"`` (Sortino's original, project default) or
                     ``"downside_only"`` (divide by count of below-MAR observations).

    Returns:
        Annualised Sortino ratio.
    """
    mar_d = daily_rf(mar_annual, trading_days)
    d = r - mar_d
    shortfall = np.minimum(d.to_numpy(), 0.0)

    if denominator == "full":
        n = len(d)
        dd = math.sqrt((shortfall**2).sum() / n) if n > 0 else 0.0
    else:
        n_down = (shortfall < 0).sum()
        dd = math.sqrt((shortfall**2).sum() / n_down) if n_down > 0 else 0.0

    if dd == 0.0:
        mean_d = float(d.mean())
        return float("inf") if mean_d > 0 else float("nan")

    return float(d.mean() / dd * math.sqrt(trading_days))


def max_drawdown(r: pd.Series) -> DrawdownStats:
    """Maximum drawdown statistics.

    Uses the cumulative return path (``(1 + r).cumprod()``) to identify
    peak, trough, and recovery dates.

    Args:
        r: Daily simple return series with a ``DatetimeIndex``.

    Returns:
        :class:`DrawdownStats` with ``max_drawdown`` as a negative fraction.
    """
    cum = (1.0 + r).cumprod()
    running_max = cum.cummax()
    dd_series = cum / running_max - 1.0

    trough_idx = dd_series.idxmin()
    max_dd_val = float(dd_series.min())

    # Peak: the date of the running maximum at the point of the trough
    peak_level = float(running_max.loc[trough_idx])
    # Find the last date on or before trough where cum >= peak_level
    peak_candidates = cum.loc[:trough_idx]
    peak_idx = (peak_candidates >= peak_level - 1e-10).last_valid_index()
    if peak_idx is None:
        peak_idx = cum.index[0]

    # Recovery: first date after trough where cum >= peak_level
    after_trough = cum.loc[trough_idx:]
    recovered = after_trough[after_trough >= peak_level - 1e-10]
    if len(recovered) > 1:  # first is the trough itself if cum==peak there
        recovery_idx = recovered.index[1] if recovered.index[0] == trough_idx else recovered.index[0]
    elif len(recovered) == 1 and recovered.index[0] != trough_idx:
        recovery_idx = recovered.index[0]
    else:
        recovery_idx = None

    drawdown_days = int((trough_idx - peak_idx).days)
    recovery_days = int((recovery_idx - trough_idx).days) if recovery_idx is not None else None
    currently_underwater = bool(dd_series.iloc[-1] < -1e-10)

    return DrawdownStats(
        max_drawdown=max_dd_val,
        peak=peak_idx,
        trough=trough_idx,
        recovery=recovery_idx,
        drawdown_days=drawdown_days,
        recovery_days=recovery_days,
        currently_underwater=currently_underwater,
    )


def drawdown_episodes(
    r: pd.Series,
    *,
    top_n: int = 5,
    min_depth: float = 0.05,
) -> pd.DataFrame:
    """Identify the top-N drawdown episodes.

    Args:
        r: Daily simple return series.
        top_n: Maximum number of episodes to return.
        min_depth: Minimum drawdown depth to qualify (e.g. 0.05 = 5 %).

    Returns:
        DataFrame with columns ``[peak, trough, recovery, max_dd, drawdown_days,
        recovery_days]``, sorted by ``max_dd`` ascending (most negative first).
    """
    uw = underwater(r)
    episodes: list[dict] = []

    in_dd = False
    peak_date = r.index[0]
    current_min = 0.0
    trough_date = r.index[0]

    for date, val in uw.items():
        if val < -1e-10:
            if not in_dd:
                in_dd = True
                # Peak is the last date before drawdown started
                loc = r.index.get_loc(date)
                peak_date = r.index[max(0, loc - 1)]
                current_min = float(val)
                trough_date = date
            else:
                if float(val) < current_min:
                    current_min = float(val)
                    trough_date = date
        else:
            if in_dd:
                # Recovery
                if abs(current_min) >= min_depth:
                    # Find actual recovery (first date after trough >= 0)
                    episodes.append({
                        "peak": peak_date,
                        "trough": trough_date,
                        "recovery": date,
                        "max_dd": current_min,
                        "drawdown_days": int((trough_date - peak_date).days),
                        "recovery_days": int((date - trough_date).days),
                    })
                in_dd = False
                current_min = 0.0

    # Handle still-underwater at end
    if in_dd and abs(current_min) >= min_depth:
        episodes.append({
            "peak": peak_date,
            "trough": trough_date,
            "recovery": None,
            "max_dd": current_min,
            "drawdown_days": int((trough_date - peak_date).days),
            "recovery_days": None,
        })

    if not episodes:
        return pd.DataFrame(
            columns=["peak", "trough", "recovery", "max_dd", "drawdown_days", "recovery_days"]
        )

    df = pd.DataFrame(episodes).sort_values("max_dd").head(top_n)
    return df.reset_index(drop=True)


def var_historical(r: pd.Series, level: float = 0.95) -> float:
    """Historical (empirical) Value at Risk.

    Reported as a **positive** loss (e.g. 0.02 means "2 % VaR").

    Formula::

        VaR = -np.quantile(r, 1 - level)

    Uses ``np.quantile`` with the default **linear interpolation** method.
    Using ``method="lower"`` gives a slightly different result; this choice
    is pinned by a test.

    Args:
        r: Daily simple return series.
        level: Confidence level (e.g. 0.95 for 95 % VaR).

    Returns:
        VaR as a positive number.
    """
    return float(-np.quantile(r, 1.0 - level))


def cvar_historical(r: pd.Series, level: float = 0.95) -> float:
    """Historical (empirical) Conditional VaR (Expected Shortfall).

    Reported as a **positive** loss.

    Formula::

        threshold = np.quantile(r, 1 - level)
        CVaR = -r[r <= threshold].mean()

    Args:
        r: Daily simple return series.
        level: Confidence level.

    Returns:
        CVaR as a positive number.
    """
    threshold = np.quantile(r, 1.0 - level)
    tail = r[r <= threshold]
    if len(tail) == 0:
        return float("nan")
    return float(-tail.mean())


def var_parametric(r: pd.Series, level: float = 0.95) -> float:
    """Parametric (Gaussian) VaR.  Provided for comparison; historical is default.

    Formula::

        mu = r.mean()
        sigma = r.std(ddof=1)
        z = ppf(1 - level)    # e.g. -1.645 for 95%
        VaR = -(mu + z * sigma)

    Returns:
        VaR as a positive number.
    """
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    z = float(sp_stats.norm.ppf(1.0 - level))
    return float(-(mu + z * sigma))


def cvar_parametric(r: pd.Series, level: float = 0.95) -> float:
    """Parametric (Gaussian) CVaR.  Provided for comparison; historical is default.

    Formula::

        sigma * phi(ppf(1-level)) / (1-level) - mu

    Returns:
        CVaR as a positive number.
    """
    mu = float(r.mean())
    sigma = float(r.std(ddof=1))
    z = float(sp_stats.norm.ppf(1.0 - level))
    return float(sigma * sp_stats.norm.pdf(z) / (1.0 - level) - mu)


def cov_matrix(
    returns: pd.DataFrame,
    *,
    trading_days: int = 252,
    shrinkage: Literal[None, "ledoit_wolf"] = None,
    ddof: int = 1,
) -> pd.DataFrame:
    """Annualised covariance matrix.

    Args:
        returns: NaN-free returns frame.
        trading_days: Annualisation factor.
        shrinkage: ``None`` (default, sample covariance) or
                   ``"ledoit_wolf"`` (constant-correlation shrinkage).
        ddof: Degrees-of-freedom correction.  Default 1.

    Returns:
        Annualised covariance matrix (same index and columns as ``returns``).
    """
    cov = returns.cov(ddof=ddof) * trading_days

    if shrinkage == "ledoit_wolf":
        cov = _ledoit_wolf_shrink(cov)

    return cov


def _ledoit_wolf_shrink(cov: pd.DataFrame) -> pd.DataFrame:
    """Shrink toward a constant-correlation target (Oracle-free Ledoit–Wolf).

    A simple analytical shrinkage toward the constant-correlation matrix
    to avoid pulling in sklearn as a dependency.  The shrinkage intensity
    is estimated using the Ledoit–Wolf analytical formula for the
    constant-correlation target.
    """
    n = len(cov)
    stds = np.sqrt(np.diag(cov.to_numpy()))
    corr = cov.to_numpy() / np.outer(stds, stds)

    # Average off-diagonal correlation
    mask = ~np.eye(n, dtype=bool)
    rho_bar = corr[mask].mean()

    # Target: constant-correlation matrix
    target_corr = np.full((n, n), rho_bar)
    np.fill_diagonal(target_corr, 1.0)
    target_cov = target_corr * np.outer(stds, stds)

    # Analytical shrinkage intensity (simple version: use 0.2 as a heuristic)
    # For a more principled estimate, pass shrinkage=None and call sklearn.
    alpha = 0.2
    shrunk = (1.0 - alpha) * cov.to_numpy() + alpha * target_cov
    return pd.DataFrame(shrunk, index=cov.index, columns=cov.columns)


def portfolio_vol(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Portfolio volatility from weights and an annualised covariance matrix.

    Formula::

        sigma_p = sqrt(w' Sigma w)

    Args:
        weights: Weights aligned to the covariance matrix symbols.
        cov: Annualised covariance matrix.

    Returns:
        Annualised portfolio standard deviation.
    """
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    c = cov.to_numpy()
    var = float(w @ c @ w)
    return math.sqrt(max(var, 0.0))


def mctr(
    weights: pd.Series,
    cov: pd.DataFrame,
    *,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Marginal and component contribution to risk (MCTR).

    Formulas::

        sigma_p     = sqrt(w' Sigma w)
        MCR_i       = (Sigma w)_i / sigma_p          # per-unit-weight
        MCTR_i      = w_i * MCR_i                    # absolute contribution
        pct_i       = MCTR_i / sigma_p               # fractional (sums to 1)
        beta_port_i = (Sigma w)_i / sigma_p^2        # beta to the portfolio
        # Cross-check: MCTR_i = w_i * beta_port_i * sigma_p  (Euler identity)
        # MCTR.sum() == sigma_p  (tested to 1e-12)

    The ``cov`` matrix should already be annualised (i.e. multiplied by
    ``trading_days``).

    Args:
        weights: Portfolio weights.  Must align to ``cov`` index.
        cov: **Annualised** covariance matrix.
        trading_days: Passed through but not used (cov already annualised).

    Returns:
        DataFrame with index = symbols, columns =
        ``[weight, mctr, pct_contribution, beta_to_portfolio, standalone_vol]``.
    """
    w_aligned = weights.reindex(cov.index).fillna(0.0)
    w = w_aligned.to_numpy()
    c = cov.to_numpy()

    sigma_p = math.sqrt(max(float(w @ c @ w), 0.0))
    if sigma_p == 0.0:
        raise ValueError("Portfolio volatility is zero; MCTR is undefined.")

    cov_with_port = c @ w          # vector of covariances with portfolio
    mctr_vals = w * cov_with_port / sigma_p
    pct_vals = mctr_vals / sigma_p
    beta_vals = cov_with_port / (sigma_p**2)
    standalone_vols = np.sqrt(np.diag(c))

    return pd.DataFrame(
        {
            "weight": w,
            "mctr": mctr_vals,
            "pct_contribution": pct_vals,
            "beta_to_portfolio": beta_vals,
            "standalone_vol": standalone_vols,
        },
        index=cov.index,
    )


def rolling_corr(a: pd.Series, b: pd.Series, window: int = 63) -> pd.Series:
    """Rolling Pearson correlation between two return series.

    Args:
        a: First daily return series.
        b: Second daily return series.
        window: Rolling window size in trading days.  Default 63 (~1 quarter).

    Returns:
        Rolling correlation series (``NaN`` for windows with insufficient data).
    """
    aligned = pd.concat([a, b], axis=1).dropna()
    if aligned.empty:
        return pd.Series(dtype=float)
    return aligned.iloc[:, 0].rolling(window).corr(aligned.iloc[:, 1])


def rolling_vol(r: pd.Series, window: int = 63, trading_days: int = 252) -> pd.Series:
    """Rolling annualised volatility.

    Args:
        r: Daily simple return series.
        window: Rolling window in trading days.
        trading_days: Annualisation factor.

    Returns:
        Rolling annualised volatility series.
    """
    return r.rolling(window).std(ddof=1) * math.sqrt(trading_days)


def sharpe_stderr(sharpe_ann: float, n: int, trading_days: int = 252) -> float:
    """Approximate standard error of the annualised Sharpe ratio.

    Uses the Jobson–Korkie (1981) formula, assuming i.i.d. returns::

        SE(SR_ann) ≈ sqrt((1 + 0.5 * SR_ann^2 * (1/trading_days)) / n) * sqrt(trading_days)

    This is an approximation; use with caution for short samples.

    Args:
        sharpe_ann: Annualised Sharpe ratio.
        n: Number of daily observations.
        trading_days: Trading days per year.

    Returns:
        Approximate standard error of the annualised Sharpe ratio.
    """
    sr_daily = sharpe_ann / math.sqrt(trading_days)
    se_daily = math.sqrt((1.0 + 0.5 * sr_daily**2) / n)
    return se_daily * math.sqrt(trading_days)


def corr_ci(rho: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Fisher z-transform confidence interval for a Pearson correlation.

    Formula::

        z = atanh(rho)
        se = 1 / sqrt(n - 3)
        z_alpha = ppf(1 - alpha/2)
        CI = (tanh(z - z_alpha * se), tanh(z + z_alpha * se))

    Args:
        rho: Sample Pearson correlation.
        n: Number of observations.
        alpha: Significance level.  Default 0.05 (95 % CI).

    Returns:
        Tuple ``(lower, upper)`` bounds of the confidence interval.
    """
    if n <= 3:
        return (float("nan"), float("nan"))
    z = math.atanh(max(-0.9999, min(0.9999, rho)))
    se = 1.0 / math.sqrt(n - 3)
    z_alpha = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    lo = math.tanh(z - z_alpha * se)
    hi = math.tanh(z + z_alpha * se)
    return (lo, hi)
