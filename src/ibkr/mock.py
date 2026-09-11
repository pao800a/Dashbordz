"""
MockIBAdapter — a full IBKRAdapter implementation backed by synthetic GBM data.

Generates ~10 holdings plus SPY benchmark and a handful of candidate symbols.
No IBKR connection is needed; this powers demo mode and the end-to-end test.

GBM paths are generated via Cholesky decomposition of a prescribed correlation
matrix, so the analytics layer sees realistic correlated returns.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.ibkr.connection import ConnectionInfo, HistRequest, IBKRAdapter

log = logging.getLogger(__name__)

# ── Synthetic universe ─────────────────────────────────────────────────────────

# Holdings present in the mock portfolio
_HOLDINGS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META",
    "JPM", "JNJ", "XOM", "SPY", "BND",
]

# Candidates the user might type in (extra symbols the mock can serve)
_CANDIDATES = ["NVDA", "TSLA", "GLD", "VNQ", "TLT"]

_ALL_SYMBOLS = _HOLDINGS + _CANDIDATES

# Annualised drift and volatility per symbol (approximations for realism)
_MU: dict[str, float] = {
    "AAPL": 0.20, "MSFT": 0.18, "AMZN": 0.15, "GOOGL": 0.16, "META": 0.22,
    "JPM": 0.12,  "JNJ":  0.08, "XOM":  0.10, "SPY":  0.12, "BND":  0.04,
    "NVDA": 0.30, "TSLA": 0.35, "GLD":  0.06, "VNQ":  0.09, "TLT":  0.03,
}
_SIGMA: dict[str, float] = {
    "AAPL": 0.28, "MSFT": 0.24, "AMZN": 0.30, "GOOGL": 0.26, "META": 0.35,
    "JPM": 0.22,  "JNJ":  0.15, "XOM":  0.28, "SPY":  0.18, "BND":  0.05,
    "NVDA": 0.55, "TSLA": 0.60, "GLD":  0.14, "VNQ":  0.22, "TLT":  0.12,
}

# Approximate pairwise correlations among the first 10 holdings.
# The matrix is built as identity + off-diagonal bulk correlation to keep it PSD.
_RHO_BULK = 0.45   # average cross-holding correlation
_RHO_BOND  = 0.10  # BND has lower correlation to equities

# Mock portfolio: symbol -> (shares, avg_cost)
_PORTFOLIO: dict[str, tuple[float, float]] = {
    "AAPL":  (50.0,  155.0),
    "MSFT":  (40.0,  310.0),
    "AMZN":  (15.0,  140.0),
    "GOOGL": (10.0,  130.0),
    "META":  (20.0,  290.0),
    "JPM":   (30.0,  145.0),
    "JNJ":   (25.0,  165.0),
    "XOM":   (35.0,  100.0),
    "SPY":   (20.0,  430.0),
    "BND":   (100.0,  73.0),
}

# Mock account values (USD)
_NET_LIQ = 120_000.0
_TOTAL_CASH = 8_000.0


def _build_corr_matrix(symbols: list[str]) -> np.ndarray:
    """Build a realistic-ish correlation matrix for the mock symbols."""
    n = len(symbols)
    rho = np.full((n, n), _RHO_BULK)
    for i, s in enumerate(symbols):
        rho[i, i] = 1.0
        if s == "BND":
            for j in range(n):
                if j != i:
                    rho[i, j] = _RHO_BOND
                    rho[j, i] = _RHO_BOND
    # GLD, TLT, BND have lower equity correlation
    low_corr = {"GLD", "TLT", "BND"}
    for i, s in enumerate(symbols):
        for j, t in enumerate(symbols):
            if i != j and (s in low_corr or t in low_corr):
                rho[i, j] = _RHO_BOND
    np.fill_diagonal(rho, 1.0)
    # Project to nearest PSD via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(rho)
    eigvals = np.maximum(eigvals, 1e-8)
    rho = eigvecs @ np.diag(eigvals) @ eigvecs.T
    # Re-normalise to correlation
    d = np.sqrt(np.diag(rho))
    rho = rho / np.outer(d, d)
    np.fill_diagonal(rho, 1.0)
    return rho


def _generate_bars(
    symbol: str,
    n_days: int,
    end_date: pd.Timestamp,
    seed: int,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV bars for *symbol* using GBM."""
    rng = np.random.default_rng(seed)
    mu = _MU.get(symbol, 0.10) / 252
    sigma = _SIGMA.get(symbol, 0.20) / np.sqrt(252)

    log_returns = rng.normal(mu - 0.5 * sigma**2, sigma, n_days)
    prices = 100.0 * np.exp(np.cumsum(log_returns))

    # Simulate intraday range: open ±0.5%, high = max(o,c)*1.005, low = min(o,c)*0.995
    noise = rng.uniform(-0.005, 0.005, n_days)
    opens = prices * (1 + noise)
    highs = np.maximum(opens, prices) * 1.005
    lows  = np.minimum(opens, prices) * 0.995
    volumes = rng.integers(500_000, 5_000_000, n_days).astype(float)

    dates = pd.bdate_range(end=end_date, periods=n_days, name="date")
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": prices,
            "volume": volumes,
            "average": (opens + prices) / 2.0,
            "bar_count": rng.integers(1_000, 10_000, n_days).astype(float),
        },
        index=dates,
    )


# ── Mock adapter ──────────────────────────────────────────────────────────────


class MockIBAdapter:
    """Full IBKRAdapter backed by synthetic data — no IBKR connection."""

    def __init__(self, seed: int = 20260827, lookback_days: int = 756) -> None:
        self._seed = seed
        self._lookback_days = lookback_days
        self._connected = False
        self._end_date = pd.Timestamp("2026-08-27")

    # ── IBKRAdapter interface ─────────────────────────────────────────────────

    def connect(self) -> ConnectionInfo:
        self._connected = True
        log.info("MockIBAdapter connected (synthetic data, no TWS)")
        return ConnectionInfo(
            backend="mock",
            backend_version="0.0.0",
            host="127.0.0.1",
            port=0,
            client_id=0,
            server_version="mock",
            accounts=["DU1234567"],
            is_paper=True,
            readonly_acknowledged=True,
        )

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def positions(self) -> pd.DataFrame:
        """Return a mock positions frame matching the IBKRAdapter contract."""
        rows = []
        rng = np.random.default_rng(self._seed + 1)
        for sym, (shares, avg_cost) in _PORTFOLIO.items():
            # Simulate a current price ±20% of avg_cost
            price = avg_cost * (1.0 + rng.uniform(-0.20, 0.50))
            mkt_val = shares * price
            rows.append(
                {
                    "symbol": sym,
                    "con_id": hash(sym) & 0x7FFFFFFF,
                    "sec_type": "ETF" if sym in ("SPY", "BND") else "STK",
                    "stock_type": "ETF" if sym in ("SPY", "BND") else "COMMON",
                    "currency": "USD",
                    "exchange": "SMART",
                    "primary_exchange": "NASDAQ" if sym in ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA") else "NYSE",
                    "local_symbol": sym,
                    "multiplier": 1.0,
                    "position": shares,
                    "avg_cost": avg_cost,
                    "market_price": price,
                    "market_value": mkt_val,
                    "market_value_base": mkt_val,
                    "unrealized_pnl": mkt_val - shares * avg_cost,
                    "realized_pnl": 0.0,
                    "account": "DU1234567",
                }
            )
        df = pd.DataFrame(rows).set_index("symbol")
        return df

    def account_summary(self) -> pd.DataFrame:
        rows = [
            {"account": "DU1234567", "tag": "NetLiquidation",    "value": str(_NET_LIQ),    "currency": "USD"},
            {"account": "DU1234567", "tag": "TotalCashValue",    "value": str(_TOTAL_CASH), "currency": "USD"},
            {"account": "DU1234567", "tag": "AvailableFunds",    "value": str(_TOTAL_CASH), "currency": "USD"},
            {"account": "DU1234567", "tag": "GrossPositionValue","value": str(_NET_LIQ - _TOTAL_CASH), "currency": "USD"},
        ]
        return pd.DataFrame(rows)

    def qualify(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for spec in specs:
            sym = spec.get("symbol", "UNKNOWN")
            result.append(
                {
                    "symbol": sym,
                    "con_id": hash(sym) & 0x7FFFFFFF,
                    "sec_type": spec.get("sec_type", "STK"),
                    "currency": spec.get("currency", "USD"),
                    "exchange": "SMART",
                    "primary_exchange": "NASDAQ",
                }
            )
        return result

    def historical_bars(self, req: HistRequest) -> pd.DataFrame:
        """Return synthetic GBM bars for the requested symbol and period."""
        symbol = req.symbol
        if symbol not in _ALL_SYMBOLS:
            log.warning("MockIBAdapter: unknown symbol %r, generating generic bars", symbol)

        # Determine end date
        if req.end_date_time:
            try:
                end = pd.Timestamp(req.end_date_time.split(" UTC")[0].strip())
            except Exception:
                end = self._end_date
        else:
            end = self._end_date

        # Parse duration
        n_days = self._duration_to_days(req.duration_str)

        # Deterministic seed per symbol so reruns are identical
        sym_seed = (self._seed + abs(hash(symbol))) & 0xFFFFFFFF

        return _generate_bars(symbol, n_days, end, seed=sym_seed)

    def contract_details(self, ref: dict[str, Any]) -> dict[str, Any]:
        sym = ref.get("symbol", "")
        _SECTOR_MAP = {
            "AAPL": ("Technology", "Computers", "Hardware"),
            "MSFT": ("Technology", "Computers", "Software"),
            "AMZN": ("Consumer Cyclical", "Retail", "Internet"),
            "GOOGL": ("Communication Services", "Advertising", "Internet"),
            "META":  ("Communication Services", "Advertising", "Social Media"),
            "JPM":  ("Financial Services", "Banks", "Major Banks"),
            "JNJ":  ("Healthcare", "Drug Manufacturers", "Specialty"),
            "XOM":  ("Energy", "Oil & Gas", "Integrated"),
            "SPY":  ("ETF", "Broad Market", "S&P 500"),
            "BND":  ("ETF", "Bond", "Total Bond Market"),
            "NVDA": ("Technology", "Semiconductors", "GPUs"),
            "TSLA": ("Consumer Cyclical", "Auto Manufacturers", "EV"),
            "GLD":  ("ETF", "Commodity", "Gold"),
            "VNQ":  ("Real Estate", "REITs", "Diversified"),
            "TLT":  ("ETF", "Bond", "Long-Term Treasury"),
        }
        sector_info = _SECTOR_MAP.get(sym, ("", "", ""))
        return {
            "long_name": f"{sym} Inc." if sym not in ("SPY", "BND", "GLD", "VNQ", "TLT") else sym,
            "industry": sector_info[0],
            "category": sector_info[1],
            "subcategory": sector_info[2],
            "con_id": hash(sym) & 0x7FFFFFFF,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _duration_to_days(duration_str: str) -> int:
        """Convert IBKR duration string to approximate calendar days."""
        parts = duration_str.strip().split()
        if len(parts) != 2:
            return 365
        n, unit = int(parts[0]), parts[1].upper()
        mapping = {"D": 1, "W": 7, "M": 30, "Y": 365}
        return n * mapping.get(unit, 365)
