"""
yfinance bulk historical-data source.

Downloads all symbols in one bulk call (yfinance supports multi-ticker
download), maps the result into the standard bars contract, and upserts
into BarCache.  Uses ``auto_adjust=True`` for total-return bars equivalent
to IBKR's ADJUSTED_LAST.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import pandas as pd

from src.data.cache import BarCache, CacheKey
from src.ibkr.market_data import FetchReport, SymbolFetchInfo

log = logging.getLogger(__name__)


def fetch_bars_yfinance(
    symbols: list[str],
    *,
    cache: BarCache,
    need_start: pd.Timestamp,
    need_end: pd.Timestamp,
    ttl_minutes: float = 720.0,
    progress_callback: Any = None,
) -> tuple[dict[str, pd.DataFrame], FetchReport]:
    """Fetch bars for all symbols via yfinance bulk download.

    One call downloads all symbols simultaneously; the result is split per
    symbol, mapped to the standard OHLCV schema, and upserted into cache.

    Args:
        symbols: Ticker symbols to download.
        cache: BarCache for write-through caching.
        need_start: Earliest date needed.
        need_end: Latest date needed.
        ttl_minutes: Cache staleness threshold — symbols with a fresh cache
                     entry are served from cache without a network call.
        progress_callback: Optional ``(symbol, status)`` callable for UI.

    Returns:
        ``(bars_dict, report)`` where ``bars_dict`` maps symbol → DataFrame.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed.  Run: pip install yfinance"
        ) from exc

    bars_dict: dict[str, pd.DataFrame] = {}
    report = FetchReport()

    # Separate cached vs to-download
    to_download = []
    for sym in symbols:
        key = CacheKey(symbol=sym, what_to_show="ADJUSTED_LAST")
        if not cache.is_stale(key, ttl_minutes=ttl_minutes):
            df = cache.read(key)
            if df is not None:
                df_clipped = df[(df.index >= need_start) & (df.index <= need_end)]
                bars_dict[sym] = df_clipped
                report.per_symbol[sym] = SymbolFetchInfo(
                    status="cache_hit",
                    what_to_show_effective="ADJUSTED_LAST",
                    n_obs=len(df_clipped),
                )
                continue
        to_download.append(sym)

    if not to_download:
        return bars_dict, report

    log.info("yfinance: downloading %d symbols", len(to_download))
    if progress_callback:
        progress_callback("(bulk)", f"downloading {len(to_download)} symbols via yfinance")

    try:
        raw = yf.download(
            tickers=to_download,
            start=need_start.strftime("%Y-%m-%d"),
            end=(need_end + timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,
            group_by="ticker" if len(to_download) > 1 else "column",
            threads=True,
            progress=False,
        )
    except Exception as exc:
        log.error("yfinance bulk download failed: %s", exc)
        for sym in to_download:
            report.per_symbol[sym] = SymbolFetchInfo(
                status="failed",
                error=str(exc),
            )
        return bars_dict, report

    if raw is None or raw.empty:
        for sym in to_download:
            report.per_symbol[sym] = SymbolFetchInfo(
                status="failed",
                error="yfinance returned empty DataFrame",
            )
        return bars_dict, report

    for sym in to_download:
        if progress_callback:
            progress_callback(sym, "parsing yfinance data")
        try:
            df_sym = _extract_symbol(raw, sym, len(to_download) == 1)
        except Exception as exc:
            log.warning("Could not extract %s from yfinance result: %s", sym, exc)
            report.per_symbol[sym] = SymbolFetchInfo(
                status="failed",
                error=str(exc),
            )
            continue

        if df_sym is None or df_sym.empty:
            report.per_symbol[sym] = SymbolFetchInfo(
                status="failed",
                error="No data in yfinance response for this symbol",
            )
            continue

        key = CacheKey(symbol=sym, what_to_show="ADJUSTED_LAST")
        try:
            cache.upsert(key, df_sym, source="yfinance", what_to_show_effective="ADJUSTED_LAST")
        except Exception as exc:
            log.warning("Cache upsert failed for %s: %s", sym, exc)

        df_clipped = df_sym[(df_sym.index >= need_start) & (df_sym.index <= need_end)]
        bars_dict[sym] = df_clipped
        report.per_symbol[sym] = SymbolFetchInfo(
            status="cold" if len(to_download) > 0 else "topped_up",
            n_requests=1,
            what_to_show_effective="ADJUSTED_LAST",
            n_obs=len(df_clipped),
        )

    return bars_dict, report


def _extract_symbol(raw: pd.DataFrame, symbol: str, single: bool) -> pd.DataFrame | None:
    """Extract and normalise one symbol's bars from a multi-ticker yf.download result."""
    if single:
        df = raw.copy()
    else:
        try:
            df = raw[symbol].copy()
        except KeyError:
            return None

    if df.empty:
        return None

    # yfinance column names: Open, High, Low, Close, Volume (after auto_adjust)
    col_map = {
        "Open":   "open",
        "High":   "high",
        "Low":    "low",
        "Close":  "close",
        "Volume": "volume",
    }
    df = df.rename(columns=col_map)

    # Keep only standard columns
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[keep].copy()

    # Add optional columns with NaN
    for col in ("average", "bar_count"):
        if col not in df.columns:
            df[col] = float("nan")

    # Normalise index
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df.sort_index()
    df = df.dropna(subset=["close"])

    return df
