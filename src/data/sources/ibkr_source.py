"""
Paced, cache-integrated IBKR historical-data source.

Uses PacingGovernor to respect IBKR rate limits and writes results
through BarCache with atomic parquet writes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pandas as pd

from src.data.cache import BarCache, CacheKey
from src.ibkr.connection import HistRequest
from src.ibkr.market_data import FetchReport, SymbolFetchInfo, plan_requests
from src.ibkr.pacing import PacingGovernor

log = logging.getLogger(__name__)

_GOVERNOR = PacingGovernor()   # module-level singleton; reset between tests


def fetch_bars_ibkr(
    symbols: list[str],
    *,
    adapter: Any,
    cache: BarCache,
    need_start: pd.Timestamp,
    need_end: pd.Timestamp,
    what_to_show: str = "ADJUSTED_LAST",
    use_rth: bool = True,
    bar_size: str = "1 day",
    ttl_minutes: float = 720.0,
    progress_callback: Any = None,
) -> tuple[dict[str, pd.DataFrame], FetchReport]:
    """Fetch bars for all symbols via IBKR, paced and cache-integrated.

    For each symbol:
    1. Check if cache is fresh → cache_hit.
    2. If stale, call ``plan_requests`` to determine what to fetch.
    3. For each request, call the adapter synchronously (the adapter's runtime
       marshals this to the background loop).
    4. Upsert results into cache.
    5. Fall back from ADJUSTED_LAST → TRADES on error 354/200.

    Returns bars clipped to [need_start, need_end].
    """
    bars_dict: dict[str, pd.DataFrame] = {}
    report = FetchReport()

    for idx, sym in enumerate(symbols):
        if progress_callback:
            progress_callback(sym, f"{idx+1}/{len(symbols)}")

        key = CacheKey(
            symbol=sym,
            what_to_show=what_to_show,
            use_rth=use_rth,
            bar_size=bar_size,
        )

        # Try cache first
        if not cache.is_stale(key, ttl_minutes=ttl_minutes):
            df = cache.read(key)
            if df is not None:
                df_clipped = df[
                    (df.index >= need_start) & (df.index <= need_end)
                ]
                bars_dict[sym] = df_clipped
                report.per_symbol[sym] = SymbolFetchInfo(
                    status="cache_hit",
                    what_to_show_effective=what_to_show,
                    n_obs=len(df_clipped),
                )
                continue

        # Plan requests
        coverage = cache.coverage(key)
        reqs = plan_requests(key, coverage, need_start, need_end)

        if not reqs:
            df = cache.read(key)
            if df is not None:
                df_clipped = df[
                    (df.index >= need_start) & (df.index <= need_end)
                ]
                bars_dict[sym] = df_clipped
                report.per_symbol[sym] = SymbolFetchInfo(
                    status="cache_hit",
                    what_to_show_effective=what_to_show,
                    n_obs=len(df_clipped),
                )
                continue

        # Fetch from IBKR
        status = "cold" if coverage == (None, None) else "topped_up"
        what_to_show_eff = what_to_show
        n_reqs = 0
        error_msg = ""

        for req in reqs:
            fingerprint = (
                f"{req.symbol}|{req.bar_size_setting}|{req.what_to_show}"
                f"|{req.use_rth}|{req.end_date_time}|{req.duration_str}"
            )
            bid_ask = req.what_to_show == "BID_ASK"

            try:
                # Synchronous call — adapter's runtime handles async internally
                loop = asyncio.new_event_loop()
                import asyncio as _asyncio

                async def _paced_fetch(r=req, fp=fingerprint, ba=bid_ask):
                    async with _GOVERNOR.slot(fp, bid_ask=ba):
                        return adapter.historical_bars(r)

                df_new = loop.run_until_complete(_paced_fetch())
                loop.close()

                if df_new is not None and not df_new.empty:
                    cache.upsert(
                        key,
                        df_new,
                        source="ibkr",
                        what_to_show_effective=what_to_show_eff,
                    )
                    n_reqs += 1

            except Exception as exc:
                err_str = str(exc)
                # Try fallback to TRADES if ADJUSTED_LAST not subscribed
                if what_to_show == "ADJUSTED_LAST" and what_to_show_eff == what_to_show:
                    log.warning(
                        "%s: ADJUSTED_LAST failed (%s), trying TRADES fallback", sym, exc
                    )
                    try:
                        fallback_req = HistRequest(
                            symbol=req.symbol,
                            con_id=req.con_id,
                            end_date_time=req.end_date_time,
                            duration_str=req.duration_str,
                            bar_size_setting=req.bar_size_setting,
                            what_to_show="TRADES",
                            use_rth=req.use_rth,
                        )
                        fallback_key = CacheKey(
                            symbol=sym,
                            what_to_show="TRADES",
                            use_rth=use_rth,
                            bar_size=bar_size,
                        )

                        loop2 = asyncio.new_event_loop()

                        async def _fallback(r2=fallback_req, fp2=f"{fingerprint}_TRADES"):
                            async with _GOVERNOR.slot(fp2, bid_ask=False):
                                return adapter.historical_bars(r2)

                        df_fb = loop2.run_until_complete(_fallback())
                        loop2.close()

                        if df_fb is not None and not df_fb.empty:
                            cache.upsert(
                                fallback_key,
                                df_fb,
                                source="ibkr",
                                what_to_show_effective="TRADES",
                            )
                            what_to_show_eff = "TRADES"
                            status = "topped_up" if status != "cold" else "cold"
                            n_reqs += 1
                    except Exception as exc2:
                        error_msg = f"ADJUSTED_LAST: {exc}; TRADES: {exc2}"
                        log.error("%s fetch failed entirely: %s", sym, error_msg)
                        break
                else:
                    error_msg = err_str
                    log.error("%s fetch failed: %s", sym, exc)
                    break

        # Read from cache after fetching
        read_key = CacheKey(
            symbol=sym,
            what_to_show=what_to_show_eff,
            use_rth=use_rth,
            bar_size=bar_size,
        )
        df = cache.read(read_key)

        if df is None or df.empty:
            report.per_symbol[sym] = SymbolFetchInfo(
                status="failed",
                n_requests=n_reqs,
                what_to_show_effective=what_to_show_eff,
                error=error_msg or "No data returned",
            )
            continue

        df_clipped = df[(df.index >= need_start) & (df.index <= need_end)]
        bars_dict[sym] = df_clipped
        report.per_symbol[sym] = SymbolFetchInfo(
            status=status,
            n_requests=n_reqs,
            what_to_show_effective=what_to_show_eff,
            n_obs=len(df_clipped),
            error=error_msg,
        )

    return bars_dict, report
