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

# Maps IBKR symbols (or auto-disambiguated SYM_CCY names) to the canonical ticker
# used for analytics and price-history fetching.
# Edit this dict to add your own cross-listings.
TICKER_MERGE_MAP: dict[str, str] = {
    # Cross-ticker aliases (different IBKR symbol, same underlying company)
    "NVD":    "NVDA",   # NVIDIA XETRA
    "TSFA":   "TSM",    # TSMC XETRA
    "CHV":    "CVX",    # Chevron XETRA
    "TSCO":   "TSCDY",  # Tesco London -> US ADR
    "NBC":    "NTIOF",  # National Bank of Canada
    # Same-ticker, different-currency listings (auto-disambiguated as SYM_CCY).
    # Both _EUR and _USD variants are mapped in case IBKR returns either currency first.
    "BBVA_EUR": "BBVA",
    "BBVA_USD": "BBVA",
    "WMT_EUR":  "WMT",
    "WMT_USD":  "WMT",
    "JNJ_EUR":  "JNJ",
    "JNJ_USD":  "JNJ",
    "TTE_EUR":  "TTE",
    "TTE_USD":  "TTE",
    # MRK_EUR / MRK_USD are intentionally absent: Merck US (MRK) ≠ Merck KGaA (MRK_EUR/MRK_USD)
}

# Maps internal display symbols -> yfinance ticker for bar fetching.
# Add entries here whenever an internal symbol (post-merge/post-disambiguation)
# doesn't match a real yfinance symbol.
# Auto-fallback: SYM_CCY symbols not listed here will strip the _CCY suffix and
# try to fetch the base symbol (e.g. MRK_EUR -> MRK if "MRK_EUR" is not listed).
YFINANCE_OVERRIDE: dict[str, str] = {
    # Non-US IBKR symbols that need an exchange suffix in yfinance
    "LDO":      "LDO.MI",    # Leonardo – Milan
    "ENEL":     "ENEL.MI",   # Enel – Milan
    "FRE":      "FRE.DE",    # Fresenius – Deutsche Börse
    "IGLG":     "IGLG.L",    # iShares – London
    "NRJ":      "NRJ.PA",    # NRJ Group – Paris
    "REY":      "REY.MI",    # Reply – Milan
    "UCG":      "UCG.MI",    # UniCredit – Milan
    "VGEK":     "VGEK.DE",   # Volkswagen ETF – Deutsche Börse
    "XMK9":     "XMK9.DE",   # XMK9 – Deutsche Börse
    "IRE":      "IRE.MI",    # IRE – Milan
    "MRL":      "MRL.MC",    # MRL – Madrid
    "UIQK":     "UIQK.F",    # UIQK – Frankfurt
    "XAIX":     "XAIX.DE",   # AI ETF – Deutsche Börse
    "TTE":      "TTE.PA",    # TotalEnergies – Paris
    # Pre-merge source aliases: different IBKR symbol, same underlying as the canonical.
    # These entries are unreachable once TICKER_MERGE_MAP renames them, but are kept here
    # so that if the merge map is ever disabled they still resolve correctly.
    "CHV":      "CHV.DE",    # Chevron – Deutsche Börse (merged into CVX)
    "NVD":      "NVD.DE",    # NVIDIA – Deutsche Börse (merged into NVDA)
    "TSCO":     "TSCO.L",    # Tesco – London (merged into TSCDY)
    "TSFA":     "TSFA.F",    # TSMC – Frankfurt (merged into TSM)
    "NBC":      "NBC.F",     # National Bank of Canada – Frankfurt (merged into NTIOF)
    # _USD disambiguated: EUR listing seen first by IBKR → USD listing gets _USD suffix
    "BBVA_USD": "BBVA",      # BBVA US ADR
    "JNJ_USD":  "JNJ",       # Johnson & Johnson US
    "MRK_USD":  "MRK",       # Merck US (separate company from Merck KGaA)
    "TTE_USD":  "TTE",       # TotalEnergies US ADR (merged into TTE)
    "WMT_USD":  "WMT",       # Walmart US
    # _EUR disambiguated: USD listing seen first by IBKR → EUR listing gets _EUR suffix
    "BBVA_EUR": "BBVA.BM",   # BBVA – Berlin (merged into BBVA)
    "JNJ_EUR":  "JNJ.DE",    # J&J – Deutsche Börse (merged into JNJ)
    "MRK_EUR":  "MRK.DE",    # Merck KGaA – Deutsche Börse (separate company from MRK US)
    "TTE_EUR":  "TTE.PA",    # TotalEnergies – Paris (merged into TTE)
    "WMT_EUR":  "WMT.DE",    # Walmart – Deutsche Börse (merged into WMT)
}

# Known currency-suffix codes produced by the SYM_CCY disambiguation scheme
_CCY_SUFFIXES = frozenset({
    "EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "HKD", "SEK", "NOK", "DKK",
})


def yfinance_symbol(internal: str) -> str:
    """Return the yfinance ticker to use when fetching data for *internal*.

    Lookup order:
    1. Explicit ``YFINANCE_OVERRIDE`` entry.
    2. Auto-strip: if ``internal`` ends with ``_CCY`` for a known currency, use the
       base symbol (e.g. ``FOO_EUR`` → ``FOO``).  This gives the USD-listed price
       history which is a reasonable proxy for analytics.
    3. Return ``internal`` unchanged.
    """
    if internal in YFINANCE_OVERRIDE:
        return YFINANCE_OVERRIDE[internal]
    parts = internal.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in _CCY_SUFFIXES:
        return parts[0]
    return internal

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


def _merge_cross_listed(pos_df: pd.DataFrame, merge_map: dict[str, str]) -> pd.DataFrame:
    """Rename secondary-listing symbols and combine market values for the same company."""
    if pos_df.empty or not merge_map:
        return pos_df

    new_idx = [merge_map.get(sym, sym) for sym in pos_df.index]
    result = pos_df.copy()
    result.index = pd.Index(new_idx, name="symbol")

    if not result.index.duplicated().any():
        return result

    merged: list[pd.Series] = []
    for sym in result.index.unique():
        group = result[result.index == sym]
        if len(group) == 1:
            merged.append(group.iloc[0])
        else:
            row = group.iloc[0].copy()
            row["position"] = float(group["position"].sum())
            row["market_value"] = float(group["market_value"].sum())
            row["market_value_base"] = float(group["market_value_base"].sum())
            row["unrealized_pnl"] = float(group["unrealized_pnl"].fillna(0).sum())
            row["realized_pnl"] = float(group["realized_pnl"].fillna(0).sum())
            total_pos = float(group["position"].abs().sum())
            if total_pos > 0:
                row["avg_cost"] = float(
                    (group["avg_cost"] * group["position"].abs()).sum() / total_pos
                )
            merged.append(row)

    return pd.DataFrame(merged)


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
    pos_df = _merge_cross_listed(pos_df, TICKER_MERGE_MAP)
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
