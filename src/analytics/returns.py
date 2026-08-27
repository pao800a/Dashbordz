"""
Return-series computation and alignment utilities.

This module is the foundation of the analytics layer.  Every downstream
function receives return series from here.

**Canonical invariants:**
- Input to analytics functions: simple daily return series (not prices).
- ``ReturnFrame``: ``pd.DataFrame``, ``DatetimeIndex("date")``, tz-naive,
  normalised to midnight, sorted, unique, **zero NaNs** after
  :func:`align_returns`.
- ``Weights``: ``pd.Series``, index = symbols, ``name="weight"``,
  **sums to 1.0** by construction.
- Returns are **simple** (``r_t = (P_t - P_{t-1}) / P_{t-1}``), never log.
  Log returns are not additive across assets: ``r_p = Σ w_i r_i`` only holds
  for simple returns.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd


# ── Public types ───────────────────────────────────────────────────────────────


@dataclass
class AlignmentReport:
    """Describes the result of :func:`align_returns`.

    All fields are populated even if no columns were dropped, so callers
    can always surface the sample-quality information to the user.
    """

    #: Per-symbol detail; index = symbol, columns as below.
    per_symbol: pd.DataFrame
    """
    Columns:
        first (date), last (date), n_obs (int), n_union_sessions (int),
        coverage (float, 0–1), included (bool), reason (str)
    """

    start: pd.Timestamp
    end: pd.Timestamp
    n_effective: int
    """Number of observations in the aligned (NaN-free) return frame."""

    dropped: list[str]
    """Symbols removed due to insufficient coverage."""

    dropped_weight: float
    """Combined portfolio weight of the dropped symbols (0 if weights not supplied)."""

    binding_symbol: str | None
    """The surviving symbol whose earliest date set the aligned start date.
    Useful for the UI to say "exclude X to recover Y months of history".
    """

    warnings: list[str]
    """Human-readable warnings about sample quality."""


# ── Core helpers ───────────────────────────────────────────────────────────────


def daily_rf(rf_annual: float, trading_days: int = 252) -> float:
    """Convert an annual risk-free rate to a daily rate.

    Uses geometric de-annualisation (not ``rf/trading_days``).

    Formula::

        daily_rf = (1 + rf_annual) ** (1 / trading_days) - 1

    Args:
        rf_annual: Annual risk-free rate as a decimal (e.g. 0.04 for 4 %).
        trading_days: Number of trading days per year.  Default 252.

    Returns:
        Daily risk-free rate as a decimal.

    Example:
        >>> abs(daily_rf(0.04) - (1.04 ** (1/252) - 1)) < 1e-15
        True
        >>> # Round-trip: compound daily rate over a year should recover rf_annual
        >>> abs((1 + daily_rf(0.04)) ** 252 - 1 - 0.04) < 1e-12
        True
    """
    return (1.0 + rf_annual) ** (1.0 / trading_days) - 1.0


def to_returns(
    prices: pd.Series | pd.DataFrame,
    *,
    method: Literal["simple", "log"] = "simple",
) -> pd.Series | pd.DataFrame:
    """Convert a price series to a return series.

    Args:
        prices: Price level series or frame.  Must have a ``DatetimeIndex``.
        method: ``"simple"`` (default) or ``"log"``.  **Always use simple**;
                log returns are provided only for reference and must not be
                passed to portfolio-level analytics.

    Returns:
        Return series / frame with the first row dropped (first price has no
        return).  Same type as input.
    """
    if method == "simple":
        return prices.pct_change(fill_method=None).iloc[1:]
    # log: provided for reference only
    return np.log(prices / prices.shift(1)).iloc[1:]  # type: ignore[return-value]


def build_returns_matrix(
    bars: dict[str, pd.DataFrame],
    *,
    price_col: str = "close",
    method: Literal["simple", "log"] = "simple",
) -> pd.DataFrame:
    """Build a returns matrix from a dict of bar DataFrames.

    Args:
        bars: Mapping of symbol → bar DataFrame with a ``DatetimeIndex`` named
              ``"date"`` and at least a ``price_col`` column.
        price_col: Column to use as the price.  Default ``"close"``.
        method: ``"simple"`` (default) or ``"log"``.

    Returns:
        ``pd.DataFrame`` with ``DatetimeIndex("date")`` and one column per
        symbol, values = daily returns.  Columns are sorted alphabetically.
        The union index is used; NaNs appear wherever a symbol lacks data.
    """
    price_series: dict[str, pd.Series] = {}
    for symbol, df in bars.items():
        if price_col not in df.columns:
            raise KeyError(f"Column {price_col!r} not found for symbol {symbol!r}")
        s = df[price_col].copy()
        s.index = pd.to_datetime(s.index).normalize()
        s.name = symbol
        price_series[symbol] = s

    if not price_series:
        return pd.DataFrame()

    prices = pd.concat(price_series, axis=1).sort_index()
    prices.index.name = "date"
    returns = to_returns(prices, method=method)
    return returns[sorted(returns.columns)]


def ann_return(
    r: pd.Series,
    *,
    trading_days: int = 252,
    method: Literal["geometric", "arithmetic"] = "geometric",
) -> float:
    """Annualise a daily return series.

    Args:
        r: Daily simple return series (not prices).
        trading_days: Number of trading days per year.  Default 252.
        method: ``"geometric"`` (default) uses compounding;
                ``"arithmetic"`` uses the mean.

    Returns:
        Annualised return as a decimal.

    Formula (geometric)::

        ann_return = (1 + r).prod() ** (trading_days / n) - 1

    Formula (arithmetic)::

        ann_return = r.mean() * trading_days
    """
    n = len(r)
    if n == 0:
        return float("nan")
    if method == "geometric":
        return float((1.0 + r).prod() ** (trading_days / n) - 1.0)
    return float(r.mean() * trading_days)


def ann_vol(r: pd.Series, *, trading_days: int = 252, ddof: int = 1) -> float:
    """Annualised volatility (standard deviation).

    Args:
        r: Daily simple return series.
        trading_days: Number of trading days per year.  Default 252.
        ddof: Degrees-of-freedom correction.  Default 1.

    Returns:
        Annualised volatility as a decimal (e.g. 0.15 for 15 %).

    Formula::

        ann_vol = r.std(ddof=ddof) * sqrt(trading_days)
    """
    return float(r.std(ddof=ddof) * math.sqrt(trading_days))


def excess_returns(
    returns: pd.Series | pd.DataFrame,
    rf_annual: float,
    trading_days: int = 252,
) -> pd.Series | pd.DataFrame:
    """Subtract the daily risk-free rate from a return series.

    Args:
        returns: Daily simple return series or frame.
        rf_annual: Annual risk-free rate as a decimal.
        trading_days: Trading days per year.  Default 252.

    Returns:
        Excess return series (same type as input).
    """
    rf_d = daily_rf(rf_annual, trading_days)
    return returns - rf_d


def cumulative(r: pd.Series) -> pd.Series:
    """Cumulative return index starting at ``1 + r[0]``.

    Args:
        r: Daily simple return series.

    Returns:
        Cumulative return series (``(1 + r).cumprod()``).
    """
    return (1.0 + r).cumprod()


def underwater(r: pd.Series) -> pd.Series:
    """Drawdown series: fraction below the running high-water mark.

    Values are in ``(-1, 0]``; 0 means a new all-time high.

    Args:
        r: Daily simple return series.

    Returns:
        Drawdown series.
    """
    cum = cumulative(r)
    return cum / cum.cummax() - 1.0


def to_base_currency(
    prices: pd.DataFrame,
    fx: pd.Series,
) -> pd.DataFrame:
    """Multiply a price frame by an FX series to convert to base currency.

    Args:
        prices: ``PriceFrame`` in local currency, ``DatetimeIndex("date")``.
        fx: Exchange rate series (local/base), same index as ``prices`` or
            reindexed via forward-fill.

    Returns:
        Price frame with values in base currency.
    """
    fx_aligned = fx.reindex(prices.index, method="ffill")
    return prices.mul(fx_aligned, axis=0)


# ── Alignment ──────────────────────────────────────────────────────────────────


def align_returns(
    returns: pd.DataFrame,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    min_coverage: float = 0.60,
    min_obs: int = 252,
    warn_obs: int = 126,
    protect: Sequence[str] = (),
    weights: pd.Series | None = None,
) -> tuple[pd.DataFrame, AlignmentReport]:
    """Align a returns matrix into a NaN-free frame for analytics.

    **Algorithm** (avoids the silent-truncation trap of a naive inner join):

    1. Compute per-column ``coverage = n_non_nan / n_union_sessions`` over the
       optional ``[start, end]`` clip.
    2. Drop columns below ``min_coverage`` **except** those in ``protect``
       (the candidate and benchmark must always survive).
    3. Inner-join (``dropna(how="any")``) the surviving columns.
    4. Warn below ``min_obs``; grey-out flag below ``warn_obs``.
    5. Report ``binding_symbol`` — the survivor whose earliest date forced the
       aligned window's start, so the UI can offer a one-click exclusion.

    Args:
        returns: Return frame (union index, may contain NaNs).
        start: Optional start clip.
        end: Optional end clip.
        min_coverage: Minimum fraction of union sessions a column must have
                      data for to be included.  Default 0.60.
        min_obs: Below this observation count the analysis is flagged.
        warn_obs: Below this count Sharpe/Sortino/alpha are greyed out.
        protect: Column names that must not be dropped (e.g. the candidate
                 and benchmark).
        weights: Portfolio weights keyed by symbol; used to compute
                 ``dropped_weight``.

    Returns:
        Tuple of (aligned NaN-free frame, :class:`AlignmentReport`).
    """
    _warns: list[str] = []
    df = returns.copy()

    if start is not None:
        df = df.loc[start:]
    if end is not None:
        df = df.loc[:end]

    if df.empty:
        empty_report = AlignmentReport(
            per_symbol=pd.DataFrame(),
            start=pd.Timestamp("NaT"),
            end=pd.Timestamp("NaT"),
            n_effective=0,
            dropped=[],
            dropped_weight=0.0,
            binding_symbol=None,
            warnings=["Empty return frame after clipping."],
        )
        return pd.DataFrame(), empty_report

    n_union = len(df)
    per_sym: dict[str, dict] = {}

    for col in df.columns:
        s = df[col].dropna()
        n_obs = len(s)
        coverage = n_obs / n_union if n_union > 0 else 0.0
        first = s.index.min() if n_obs > 0 else pd.NaT
        last = s.index.max() if n_obs > 0 else pd.NaT
        per_sym[col] = {
            "first": first,
            "last": last,
            "n_obs": n_obs,
            "n_union_sessions": n_union,
            "coverage": coverage,
            "included": True,
            "reason": "ok",
        }

    # Drop low-coverage columns (except protected)
    dropped: list[str] = []
    protect_set = set(protect)
    for col in list(df.columns):
        if col in protect_set:
            continue
        if per_sym[col]["coverage"] < min_coverage:
            per_sym[col]["included"] = False
            per_sym[col]["reason"] = (
                f"coverage {per_sym[col]['coverage']:.1%} < min_coverage {min_coverage:.1%}"
            )
            dropped.append(col)

    df_surviving = df.drop(columns=dropped)

    # Inner join — drop any remaining NaN rows
    df_aligned = df_surviving.dropna(how="any")

    n_effective = len(df_aligned)

    # Compute dropped weight
    dropped_weight = 0.0
    if weights is not None:
        dropped_weight = float(
            weights.reindex(dropped).fillna(0.0).clip(lower=0).sum()
        )
        if dropped_weight > 0.10:
            _warns.append(
                f"Dropped {dropped_weight:.1%} of portfolio weight due to insufficient "
                f"coverage: {dropped}. Consider a shorter lookback window."
            )

    # Binding symbol — the survivor whose first *non-NaN* date in the
    # *original* (pre-inner-join) frame is latest.  This identifies the
    # symbol whose short history caused the aligned window to start later.
    binding_symbol: str | None = None
    if not df_aligned.empty:
        first_dates: dict[str, pd.Timestamp] = {}
        for col in df_aligned.columns:
            fvi = df_surviving[col].first_valid_index()
            if fvi is not None:
                first_dates[col] = fvi
        if first_dates:
            binding_symbol = max(first_dates, key=lambda k: first_dates[k])  # type: ignore[arg-type]

    # Sample-quality warnings
    if n_effective < min_obs:
        _warns.append(
            f"Only {n_effective} aligned observations (< min_obs={min_obs}). "
            "Risk metrics may be unreliable."
        )
    elif n_effective < warn_obs:
        _warns.append(
            f"Only {n_effective} aligned observations (< warn_obs={warn_obs}). "
            "Sharpe, Sortino, and alpha are shown with a warning."
        )

    if dropped:
        _warns.append(
            f"Dropped {len(dropped)} symbol(s) with insufficient coverage: {dropped}."
        )

    per_sym_df = pd.DataFrame.from_dict(per_sym, orient="index")
    per_sym_df.index.name = "symbol"

    # Renormalise report's n_obs after inner join
    for col in df_aligned.columns:
        per_sym[col]["n_obs"] = int(n_effective)

    aligned_start = df_aligned.index.min() if not df_aligned.empty else pd.NaT
    aligned_end = df_aligned.index.max() if not df_aligned.empty else pd.NaT

    report = AlignmentReport(
        per_symbol=per_sym_df,
        start=aligned_start,
        end=aligned_end,
        n_effective=n_effective,
        dropped=dropped,
        dropped_weight=dropped_weight,
        binding_symbol=binding_symbol,
        warnings=_warns,
    )

    return df_aligned, report


# ── Portfolio return series ────────────────────────────────────────────────────


def portfolio_return_series(
    returns: pd.DataFrame,
    weights: pd.Series,
    *,
    mode: Literal["fixed", "drift"] = "fixed",
    name: str = "PORTFOLIO",
) -> pd.Series:
    """Construct a daily portfolio return series from a returns matrix.

    .. warning::
        **Look-ahead bias in FIXED mode.**  ``mode="fixed"`` applies *today's*
        weights to every historical date — i.e. a constant-weight, daily-
        rebalanced proxy.  The portfolio I hold today has large weights in
        assets that already went up, so the synthetic **return and Sharpe are
        biased upward** compared with buy-and-hold.  The **risk metrics**
        (vol, correlations, betas, MCTR) are approximately unbiased and are
        the intended output of this tool.  Do not present the "before" CAGR
        as a track record.

    .. note::
        ``r_p = Σ w_i r_i`` holds exactly for **simple** (not log) returns.
        This is why simple returns are the canonical form in this project.

    Args:
        returns: NaN-free return frame (output of :func:`align_returns`).
        weights: Portfolio weights summing to 1.0.  Must be aligned to the
                 columns of ``returns`` (extra symbols in ``weights`` are
                 dropped; extra symbols in ``returns`` get zero weight).
        mode: ``"fixed"`` (default) applies today's weights to all dates.
              ``"drift"`` is a buy-and-hold simulation from the first date.
        name: Name of the output series.

    Returns:
        Daily portfolio return series with the same index as ``returns``.
    """
    # Align weights to returns columns
    w = weights.reindex(returns.columns).fillna(0.0)
    if abs(w.sum() - 1.0) > 1e-9:
        # Warn rather than silently normalise — the caller should provide
        # correctly normalised weights.
        warnings.warn(
            f"Weights sum to {w.sum():.6f}, not 1.0. Normalising.",
            stacklevel=2,
        )
        w = w / w.sum()

    if mode == "fixed":
        # FIXED: r_p,t = Σ w_i * r_i,t  (simple weighted sum)
        r_p = (returns * w.values).sum(axis=1)
        r_p.name = name
        return r_p

    # DRIFT: buy-and-hold from the start date
    # Value path: V_t = Σ_i w_i * (1 + r_i,0) * (1 + r_i,1) * ... * (1 + r_i,t-1)
    # Portfolio return: r_p,t = V_t / V_{t-1} - 1
    cum = (1.0 + returns).cumprod()  # cumulative price relatives, starting at 1+r[0]
    # Dollar value of each asset (starting allocation = w_i * 1)
    value = cum * w.values
    total_value = value.sum(axis=1)
    r_p = total_value.pct_change(fill_method=None)
    # First observation: the return *is* the weighted sum of first-period returns
    r_p.iloc[0] = (returns.iloc[0] * w.values).sum()
    r_p.name = name
    return r_p
