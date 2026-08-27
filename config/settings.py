"""
Centralised, typed settings for Dashbordz.

All configuration is loaded from environment variables (or a .env file).
A frozen singleton is produced by :func:`get_settings`; the result is
cached with :func:`functools.lru_cache` so it is loaded exactly once per
process.

Usage::

    from config.settings import get_settings
    cfg = get_settings()
    print(cfg.ib_port)

To override in tests::

    import config.settings as _cfg
    _cfg.get_settings.cache_clear()
    monkeypatch.setenv("IB_PORT", "7497")
    cfg = _cfg.get_settings()
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()  # no-op if .env does not exist


# ── Enumerations ───────────────────────────────────────────────────────────────


class Backend(StrEnum):
    """Which ib_* library (or mock) to use for IBKR connectivity."""

    IB_ASYNC = "ib_async"
    IB_INSYNC = "ib_insync"
    MOCK = "mock"


class PriceSource(StrEnum):
    """Where to fetch historical price bars."""

    IBKR = "ibkr"
    YFINANCE = "yfinance"


class Funding(StrEnum):
    """How the hypothetical purchase of a candidate is funded in what-if."""

    PRO_RATA = "pro_rata"
    """Sell existing holdings proportionally; portfolio value unchanged."""

    IDLE_CASH = "idle_cash"
    """Spend cash already in the account; total portfolio value unchanged.
    Requires a CASH pseudo-column in the returns matrix earning daily_rf."""

    NEW_CASH = "new_cash"
    """External deposit; portfolio value grows by the invested amount."""


class RebalanceMode(StrEnum):
    """How the synthetic portfolio return series is constructed historically."""

    FIXED = "fixed"
    """Apply *today's* weights to every historical date (daily rebalancing).
    Introduces look-ahead bias in return levels; risk numbers are unbiased."""

    DRIFT = "drift"
    """Buy-and-hold from the start of the analysis window; weights drift
    with prices. Return levels are less biased; harder to compute MCTR."""


class SortinoDenom(StrEnum):
    """Denominator convention for the Sortino downside deviation."""

    FULL = "full"
    """Divide by the total number of observations (Sortino's original).
    The convention used throughout this project."""

    DOWNSIDE_ONLY = "downside_only"
    """Divide by the number of below-MAR observations only (more common in
    practitioner literature; gives a larger downside vol and lower ratio)."""


# ── Settings dataclass ─────────────────────────────────────────────────────────


def _default_cache_dir() -> Path:
    """Return the default cache directory outside OneDrive.

    Using %LOCALAPPDATA% prevents cached holdings from syncing to the cloud
    and avoids the OneDrive file-lock flakiness that can break atomic writes.
    """
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home()
    return Path(base) / "Dashbordz" / "cache"


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    return float(raw) if raw is not None else default


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    return int(raw) if raw is not None else default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Settings:
    """Frozen settings singleton.  All fields have validated defaults.

    Do NOT instantiate directly — use :func:`get_settings`.
    """

    # ── IBKR connection ──────────────────────────────────────────────────────
    ib_host: str = field(default_factory=lambda: _env_str("IB_HOST", "127.0.0.1"))
    ib_port: int = field(default_factory=lambda: _env_int("IB_PORT", 7497))
    ib_client_id: int = field(default_factory=lambda: _env_int("IB_CLIENT_ID", 17))
    ib_account: str = field(default_factory=lambda: _env_str("IB_ACCOUNT", ""))
    ib_readonly_ack: bool = field(default_factory=lambda: _env_bool("IB_READONLY_ACK", False))
    connect_timeout_s: float = field(
        default_factory=lambda: _env_float("CONNECT_TIMEOUT_S", 10.0)
    )
    request_timeout_s: float = field(
        default_factory=lambda: _env_float("REQUEST_TIMEOUT_S", 60.0)
    )

    # ── Backend / source ────────────────────────────────────────────────────
    backend: Backend = field(
        default_factory=lambda: Backend(_env_str("BACKEND", "ib_async"))
    )
    price_source: PriceSource = field(
        default_factory=lambda: PriceSource(_env_str("PRICE_SOURCE", "ibkr"))
    )
    market_data_type: int = field(
        default_factory=lambda: _env_int("MARKET_DATA_TYPE", 3)
    )  # 3 = delayed; use 1 for live

    # ── Universe / analysis ──────────────────────────────────────────────────
    benchmark: str = field(default_factory=lambda: _env_str("BENCHMARK", "SPY"))
    lookback_years: float = field(
        default_factory=lambda: _env_float("LOOKBACK_YEARS", 3.0)
    )
    what_to_show: str = field(
        default_factory=lambda: _env_str("WHAT_TO_SHOW", "ADJUSTED_LAST")
    )
    use_rth: bool = field(default_factory=lambda: _env_bool("USE_RTH", True))
    base_currency: str = field(default_factory=lambda: _env_str("BASE_CURRENCY", "USD"))

    # ── Math conventions ─────────────────────────────────────────────────────
    trading_days: int = field(default_factory=lambda: _env_int("TRADING_DAYS", 252))
    risk_free_rate: float = field(
        default_factory=lambda: _env_float("RISK_FREE_RATE", 0.04)
    )  # annual, decimal
    var_level_lo: float = 0.95
    var_level_hi: float = 0.99
    downside_quantile: float = field(
        default_factory=lambda: _env_float("DOWNSIDE_QUANTILE", 0.10)
    )
    sortino_mar: float = field(
        default_factory=lambda: _env_float("SORTINO_MAR", 0.0)
    )  # annual MAR for Sortino
    sortino_denominator: SortinoDenom = SortinoDenom.FULL
    rebalance: RebalanceMode = RebalanceMode.FIXED
    cov_shrinkage: Literal[None, "ledoit_wolf"] = None

    # ── Sample-quality thresholds ────────────────────────────────────────────
    min_obs: int = field(default_factory=lambda: _env_int("MIN_OBS", 252))
    """Minimum observations to include a symbol (else included but greyed out)."""
    warn_obs: int = field(default_factory=lambda: _env_int("WARN_OBS", 126))
    """Below this count, Sharpe/Sortino/alpha are shown with a warning."""
    min_coverage: float = field(
        default_factory=lambda: _env_float("MIN_COVERAGE", 0.60)
    )
    """Minimum fraction of the union date range a symbol must have data for."""

    # ── Cache ────────────────────────────────────────────────────────────────
    cache_dir: Path = field(default_factory=_default_cache_dir)
    cache_ttl_minutes: int = field(
        default_factory=lambda: _env_int("CACHE_TTL_MINUTES", 720)
    )

    # ── IBKR pacing rules (from published IBKR docs) ─────────────────────────
    max_concurrent_hist: int = 5
    hist_per_2s: int = 6
    hist_per_10min: int = 60
    identical_gap_s: float = 15.0
    max_duration_per_request: str = "1 Y"

    def __post_init__(self) -> None:  # noqa: D401
        """Validate settings at construction time."""
        if not (1 <= self.ib_port <= 65535):
            raise ValueError(f"IB_PORT must be 1–65535, got {self.ib_port}")
        if not (0.0 <= self.risk_free_rate <= 0.25):
            raise ValueError(
                f"RISK_FREE_RATE must be 0–0.25 (annual decimal), got {self.risk_free_rate}"
            )
        if not (0.0 < self.downside_quantile < 0.5):
            raise ValueError(
                f"DOWNSIDE_QUANTILE must be in (0, 0.5), got {self.downside_quantile}"
            )
        if not (0.0 < self.min_coverage <= 1.0):
            raise ValueError(
                f"MIN_COVERAGE must be in (0, 1], got {self.min_coverage}"
            )
        if self.trading_days < 200:
            raise ValueError(
                f"TRADING_DAYS looks wrong: {self.trading_days} (typical is 252)"
            )
        # Warn about potentially dangerous ports (live accounts)
        _LIVE_PORTS = {7496, 4001}
        if self.ib_port in _LIVE_PORTS:
            import warnings

            warnings.warn(
                f"IB_PORT={self.ib_port} looks like a LIVE account port. "
                "Ensure Read-Only API is ticked in TWS/Gateway and IB_READONLY_ACK=true.",
                stacklevel=2,
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached :class:`Settings` singleton.

    In tests, call ``get_settings.cache_clear()`` then set env vars to get a
    fresh instance::

        import config.settings as _cfg
        _cfg.get_settings.cache_clear()
        monkeypatch.setenv("IB_PORT", "4002")
        cfg = _cfg.get_settings()
    """
    return Settings()
