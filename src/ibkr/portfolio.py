"""
Portfolio snapshot construction from IBKR positions.

Reads positions via the adapter, FX-converts market values to the base
currency, computes weights, and separates holdings into "analysed" and
"excluded" buckets (options, futures, unknown, tiny positions).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

_ANALYSABLE_TYPES = {"STK", "ETF"}
_MIN_WEIGHT = 0.001          # positions below 0.1% of NAV go to excluded


@dataclass
class PortfolioSnapshot:
    """Everything the analytics layer needs from IBKR."""

    asof: pd.Timestamp
    positions: pd.DataFrame        # analysed holdings, indexed by symbol
    excluded: pd.DataFrame         # excluded holdings with reason
    weights: pd.Series             # symbol → weight, sums to 1.0
    net_liquidation: float
    total_cash: float
    base_currency: str
    warnings: list[str] = field(default_factory=list)


def positions_frame(adapter: Any) -> pd.DataFrame:
    """Fetch the raw positions frame from the adapter (already in adapter format).

    The adapter's ``positions()`` method returns a DataFrame indexed by symbol
    with the columns defined in CLAUDE.md.  We just pass it through here so
    callers can import from this module rather than the adapter directly.
    """
    return adapter.positions()


def account_summary_frame(adapter: Any) -> pd.DataFrame:
    """Fetch account summary tags."""
    return adapter.account_summary()


def _extract_float_tag(df: pd.DataFrame, tag: str) -> float:
    """Extract a numeric value from an account_summary frame by tag name."""
    rows = df[df["tag"] == tag]
    if rows.empty:
        return 0.0
    try:
        return float(rows.iloc[0]["value"])
    except (ValueError, KeyError):
        return 0.0


def weights_from_positions(
    positions: pd.DataFrame,
    net_liq: float,
) -> tuple[pd.Series, list[str]]:
    """Compute fractional weights from market values.

    Args:
        positions: DataFrame indexed by symbol with a ``market_value_base`` column.
        net_liq: Total account net liquidation value in base currency.

    Returns:
        ``(weights, warnings)`` where weights is a Series indexed by symbol
        summing to 1.0 (net of cash).
    """
    warnings: list[str] = []
    if net_liq <= 0:
        warnings.append(f"Net liquidation value is {net_liq:.2f} — cannot compute weights.")
        return pd.Series(dtype=float, name="weight"), warnings

    mv = positions["market_value_base"].copy()
    # Negative market values (short positions) are kept — weights can be negative
    total_pos_value = mv.abs().sum()
    if total_pos_value == 0:
        warnings.append("All positions have zero market value.")
        return pd.Series(dtype=float, name="weight"), warnings

    weights = (mv / net_liq).rename("weight")
    wsum = weights.sum()
    if abs(wsum - 1.0) > 0.10:
        warnings.append(
            f"Weights sum to {wsum:.3f} (expected ~1.0). "
            "Cash and excluded positions account for the remainder."
        )
    return weights, warnings


def snapshot(
    adapter: Any,
    base_currency: str = "USD",
) -> PortfolioSnapshot:
    """Build a full PortfolioSnapshot from the adapter.

    Steps:
    1. Fetch positions and account summary.
    2. Separate analysable (STK/ETF) from excluded (options, futures, tiny, unknown).
    3. Compute weights from market_value_base.

    Args:
        adapter: An IBKRAdapter (or MockIBAdapter).
        base_currency: Base currency for normalisation.

    Returns:
        A PortfolioSnapshot ready for the analytics layer.
    """
    warnings: list[str] = []

    pos_df = adapter.positions()
    acct_df = adapter.account_summary()

    net_liq = _extract_float_tag(acct_df, "NetLiquidation")
    total_cash = _extract_float_tag(acct_df, "TotalCashValue")

    if net_liq <= 0:
        # Fallback: sum market values
        net_liq = float(pos_df["market_value_base"].sum()) + total_cash
        if net_liq > 0:
            warnings.append(
                "NetLiquidation not in account summary — estimated from position market values."
            )

    # ── Separate analysable vs excluded ──────────────────────────────────────
    analysable_mask = pos_df["sec_type"].isin(_ANALYSABLE_TYPES)
    tiny_mask = pos_df["market_value_base"].abs() / max(net_liq, 1.0) < _MIN_WEIGHT

    excluded_rows = []
    analysable_idx = []

    for sym, row in pos_df.iterrows():
        is_tiny = bool(tiny_mask.loc[sym])
        is_analysable_type = bool(analysable_mask.loc[sym])
        if not is_analysable_type:
            excluded_rows.append({
                "symbol": sym,
                "sec_type": row["sec_type"],
                "market_value_base": row["market_value_base"],
                "weight": row["market_value_base"] / net_liq if net_liq else 0.0,
                "reason": f"sec_type={row['sec_type']} not in {_ANALYSABLE_TYPES}",
            })
        elif is_tiny:
            excluded_rows.append({
                "symbol": sym,
                "sec_type": row["sec_type"],
                "market_value_base": row["market_value_base"],
                "weight": row["market_value_base"] / net_liq if net_liq else 0.0,
                "reason": f"position < {_MIN_WEIGHT*100:.1f}% of NAV",
            })
        else:
            analysable_idx.append(sym)

    excluded_df = pd.DataFrame(excluded_rows).set_index("symbol") if excluded_rows else pd.DataFrame()
    analysable_df = pos_df.loc[analysable_idx]

    if analysable_df.empty:
        warnings.append("No analysable STK/ETF positions found.")

    # Dropped weight
    if not excluded_df.empty:
        dropped_weight = excluded_df["weight"].abs().sum()
        if dropped_weight > 0.10:
            warnings.append(
                f"Excluded positions account for {dropped_weight*100:.1f}% of NAV. "
                "Risk metrics reflect only the analysable portion."
            )

    weights, w_warnings = weights_from_positions(analysable_df, net_liq)
    warnings.extend(w_warnings)

    # Renormalise to 1.0 within the analysable set
    wsum = weights.sum()
    if wsum != 0 and abs(wsum) > 1e-9:
        weights = (weights / wsum).rename("weight")

    return PortfolioSnapshot(
        asof=pd.Timestamp.now(tz="UTC").tz_localize(None),
        positions=analysable_df,
        excluded=excluded_df,
        weights=weights,
        net_liquidation=net_liq,
        total_cash=total_cash,
        base_currency=base_currency,
        warnings=warnings,
    )
