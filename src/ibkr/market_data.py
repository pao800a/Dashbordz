"""
IBKR market-data planning and dispatch.

``plan_requests`` is a pure function (no I/O) that determines which historical
data requests are needed given current cache coverage and a desired date range.
Tests assert on this function directly.

``fetch_bars`` dispatches to the configured price source (IBKR or yfinance)
and returns a dict of bars DataFrames plus a FetchReport.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import pandas as pd

from src.data.cache import BarCache, CacheKey
from src.ibkr.connection import HistRequest

log = logging.getLogger(__name__)


# ── FetchReport ───────────────────────────────────────────────────────────────


@dataclass
class SymbolFetchInfo:
    """Per-symbol result from fetch_bars."""

    status: str         # cache_hit | topped_up | backfilled | cold | clipped | failed
    n_requests: int = 0
    wait_s: float = 0.0
    what_to_show_effective: str = "ADJUSTED_LAST"
    n_obs: int = 0
    error: str = ""


@dataclass
class FetchReport:
    """Aggregate fetch statistics for one fetch_bars() call."""

    per_symbol: dict[str, SymbolFetchInfo] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        """Return a tidy DataFrame for display in the Diagnostics tab."""
        if not self.per_symbol:
            return pd.DataFrame()
        rows = [
            {"symbol": sym, **vars(info)}
            for sym, info in self.per_symbol.items()
        ]
        return pd.DataFrame(rows).set_index("symbol")


# ── Request planning ──────────────────────────────────────────────────────────

# IBKR caps single daily-bar requests at 1 Y
_MAX_DURATION = "1 Y"
_OVERLAP_DAYS = 3   # overlap to avoid weekend/holiday gaps at boundaries


def plan_requests(
    key: CacheKey,
    cache_coverage: tuple[pd.Timestamp | None, pd.Timestamp | None],
    need_start: pd.Timestamp,
    need_end: pd.Timestamp,
) -> list[HistRequest]:
    """Determine what IBKR historical-data requests are needed.

    Pure function — no I/O, no IBKR calls.  The tests assert on this directly.

    Rules:
    - If cache fully covers [need_start, need_end]: return [].
    - If cache covers the tail but not the head (backfill needed): chain
      requests backwards from cached_first in 1Y slices.
    - If cache exists but needs a tail top-up: one request with end_date_time=""
      (meaning "now") covering the gap + overlap.
    - No cache at all: full chain from need_end backwards.
    - Tail top-up request always runs first (fresher data > backfill).

    Args:
        key: CacheKey identifying the bar series.
        cache_coverage: ``(first, last)`` from BarCache.coverage(), or ``(None, None)``.
        need_start: Earliest date we need data for.
        need_end: Latest date we need data for (typically today).

    Returns:
        Ordered list of HistRequest objects, tail-first.
    """
    first_cached, last_cached = cache_coverage
    requests: list[HistRequest] = []

    def make_req(end_dt: str, duration: str) -> HistRequest:
        return HistRequest(
            symbol=key.symbol,
            con_id=None,
            end_date_time=end_dt,
            duration_str=duration,
            bar_size_setting=key.bar_size,
            what_to_show=key.what_to_show,
            use_rth=key.use_rth,
        )

    # ── Case 1: cache fully covers need ──────────────────────────────────────
    if first_cached is not None and last_cached is not None:
        if first_cached <= need_start and last_cached >= need_end - timedelta(days=1):
            return []

        # ── Case 2: tail top-up ───────────────────────────────────────────────
        tail_reqs: list[HistRequest] = []
        if last_cached is not None and last_cached < need_end:
            gap_days = (need_end - last_cached).days + _OVERLAP_DAYS
            tail_reqs.append(make_req("", f"{min(gap_days, 365)} D"))

        # ── Case 3: backfill head ─────────────────────────────────────────────
        backfill_reqs: list[HistRequest] = []
        backfill_end = first_cached if first_cached is not None else need_end
        cursor = backfill_end
        while cursor > need_start:
            end_str = cursor.strftime("%Y%m%d 23:59:59 UTC")
            backfill_reqs.append(make_req(end_str, "1 Y"))
            cursor -= timedelta(days=365)

        # Tail first, then backfill
        requests = tail_reqs + backfill_reqs
        return requests

    # ── Case 4: no cache — full chain ─────────────────────────────────────────
    # First request: end="" (current), covers most recent 1Y
    requests.append(make_req("", "1 Y"))
    cursor = need_end - timedelta(days=365)
    while cursor > need_start:
        end_str = cursor.strftime("%Y%m%d 23:59:59 UTC")
        requests.append(make_req(end_str, "1 Y"))
        cursor -= timedelta(days=365)

    return requests


# ── fetch_bars ────────────────────────────────────────────────────────────────


def fetch_bars(
    symbols: list[str],
    adapter: Any,
    cache: BarCache,
    *,
    need_start: pd.Timestamp,
    need_end: pd.Timestamp,
    what_to_show: str = "ADJUSTED_LAST",
    use_rth: bool = True,
    bar_size: str = "1 day",
    price_source: str = "ibkr",
    ttl_minutes: float = 720.0,
    progress_callback: Any = None,
) -> tuple[dict[str, pd.DataFrame], FetchReport]:
    """Fetch historical bars for all symbols, using the cache where possible.

    Args:
        symbols: List of ticker symbols.
        adapter: IBKRAdapter (or MockIBAdapter).
        cache: BarCache instance.
        need_start: Start of the desired history window.
        need_end: End (typically today).
        what_to_show: IBKR whatToShow parameter.
        use_rth: Use regular trading hours only.
        bar_size: IBKR barSizeSetting.
        price_source: ``"ibkr"`` | ``"yfinance"``.
        ttl_minutes: Cache staleness threshold.
        progress_callback: Optional callable ``(symbol, status)`` for UI.

    Returns:
        ``(bars_dict, report)`` where ``bars_dict`` maps symbol → DataFrame.
    """
    if price_source == "yfinance":
        from src.data.sources.yf_source import fetch_bars_yfinance
        return fetch_bars_yfinance(
            symbols,
            cache=cache,
            need_start=need_start,
            need_end=need_end,
            progress_callback=progress_callback,
        )

    from src.data.sources.ibkr_source import fetch_bars_ibkr
    return fetch_bars_ibkr(
        symbols,
        adapter=adapter,
        cache=cache,
        need_start=need_start,
        need_end=need_end,
        what_to_show=what_to_show,
        use_rth=use_rth,
        bar_size=bar_size,
        ttl_minutes=ttl_minutes,
        progress_callback=progress_callback,
    )
