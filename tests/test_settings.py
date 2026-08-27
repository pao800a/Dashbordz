"""Tests for config.settings — env parsing, validators, and defaults."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest

import config.settings as _cfg_module
from config.settings import Backend, Funding, PriceSource, RebalanceMode, Settings, SortinoDenom


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Each test gets a clean settings singleton."""
    _cfg_module.get_settings.cache_clear()
    yield
    _cfg_module.get_settings.cache_clear()


# ── Defaults ──────────────────────────────────────────────────────────────────


def test_defaults(monkeypatch):
    """Default values are sensible and do not require any env vars."""
    # Remove env vars that might be set in the developer's shell
    for key in [
        "IB_HOST", "IB_PORT", "IB_CLIENT_ID", "IB_ACCOUNT", "IB_READONLY_ACK",
        "BACKEND", "PRICE_SOURCE", "BENCHMARK", "LOOKBACK_YEARS", "RISK_FREE_RATE",
        "BASE_CURRENCY", "CACHE_TTL_MINUTES",
    ]:
        monkeypatch.delenv(key, raising=False)

    cfg = _cfg_module.get_settings()

    assert cfg.ib_host == "127.0.0.1"
    assert cfg.ib_port == 7497
    assert cfg.ib_client_id == 17
    assert cfg.ib_account == ""
    assert cfg.ib_readonly_ack is False
    assert cfg.backend == Backend.IB_ASYNC
    assert cfg.price_source == PriceSource.IBKR
    assert cfg.benchmark == "SPY"
    assert cfg.lookback_years == 3.0
    assert cfg.risk_free_rate == 0.04
    assert cfg.base_currency == "USD"
    assert cfg.trading_days == 252
    assert cfg.min_obs == 252
    assert cfg.warn_obs == 126
    assert abs(cfg.min_coverage - 0.60) < 1e-12
    assert cfg.cache_ttl_minutes == 720
    assert isinstance(cfg.cache_dir, Path)
    assert str(cfg.cache_dir).endswith("Dashbordz" + os.sep + "cache")


# ── Env var parsing ───────────────────────────────────────────────────────────


def test_port_from_env(monkeypatch):
    monkeypatch.setenv("IB_PORT", "4002")
    cfg = _cfg_module.get_settings()
    assert cfg.ib_port == 4002


def test_backend_enum_parsing(monkeypatch):
    monkeypatch.setenv("BACKEND", "mock")
    cfg = _cfg_module.get_settings()
    assert cfg.backend == Backend.MOCK


def test_price_source_yfinance(monkeypatch):
    monkeypatch.setenv("PRICE_SOURCE", "yfinance")
    cfg = _cfg_module.get_settings()
    assert cfg.price_source == PriceSource.YFINANCE


def test_readonly_ack_true(monkeypatch):
    for val in ["true", "True", "TRUE", "1", "yes"]:
        _cfg_module.get_settings.cache_clear()
        monkeypatch.setenv("IB_READONLY_ACK", val)
        assert _cfg_module.get_settings().ib_readonly_ack is True


def test_readonly_ack_false(monkeypatch):
    for val in ["false", "False", "0", "no"]:
        _cfg_module.get_settings.cache_clear()
        monkeypatch.setenv("IB_READONLY_ACK", val)
        assert _cfg_module.get_settings().ib_readonly_ack is False


def test_risk_free_rate_from_env(monkeypatch):
    monkeypatch.setenv("RISK_FREE_RATE", "0.0525")
    cfg = _cfg_module.get_settings()
    assert abs(cfg.risk_free_rate - 0.0525) < 1e-12


# ── Validators ────────────────────────────────────────────────────────────────


def test_invalid_port_zero():
    with pytest.raises(ValueError, match="IB_PORT"):
        Settings(ib_port=0)


def test_invalid_port_too_large():
    with pytest.raises(ValueError, match="IB_PORT"):
        Settings(ib_port=99999)


def test_rf_too_high():
    with pytest.raises(ValueError, match="RISK_FREE_RATE"):
        Settings(risk_free_rate=0.30)


def test_rf_negative():
    with pytest.raises(ValueError, match="RISK_FREE_RATE"):
        Settings(risk_free_rate=-0.01)


def test_invalid_downside_quantile_zero():
    with pytest.raises(ValueError, match="DOWNSIDE_QUANTILE"):
        Settings(downside_quantile=0.0)


def test_invalid_min_coverage():
    with pytest.raises(ValueError, match="MIN_COVERAGE"):
        Settings(min_coverage=0.0)


def test_invalid_trading_days():
    with pytest.raises(ValueError, match="TRADING_DAYS"):
        Settings(trading_days=50)


def test_live_port_warns():
    """Live account ports should emit a warning (but not raise)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Settings(ib_port=7496)
        assert any("LIVE" in str(x.message) for x in w)


# ── Frozen ───────────────────────────────────────────────────────────────────


def test_settings_are_frozen():
    cfg = _cfg_module.get_settings()
    with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
        cfg.ib_port = 9999  # type: ignore[misc]


# ── Cache behaviour ───────────────────────────────────────────────────────────


def test_singleton_identity(monkeypatch):
    monkeypatch.delenv("IB_PORT", raising=False)
    cfg1 = _cfg_module.get_settings()
    cfg2 = _cfg_module.get_settings()
    assert cfg1 is cfg2


def test_cache_clear_gives_fresh_instance(monkeypatch):
    monkeypatch.setenv("IB_PORT", "7497")
    cfg1 = _cfg_module.get_settings()

    _cfg_module.get_settings.cache_clear()
    monkeypatch.setenv("IB_PORT", "4002")
    cfg2 = _cfg_module.get_settings()

    assert cfg1.ib_port == 7497
    assert cfg2.ib_port == 4002


# ── Enum coverage ─────────────────────────────────────────────────────────────


def test_all_backends_parseable():
    assert Backend("ib_async") == Backend.IB_ASYNC
    assert Backend("ib_insync") == Backend.IB_INSYNC
    assert Backend("mock") == Backend.MOCK


def test_funding_enum():
    assert Funding.PRO_RATA == "pro_rata"
    assert Funding.IDLE_CASH == "idle_cash"
    assert Funding.NEW_CASH == "new_cash"


def test_rebalance_enum():
    assert RebalanceMode.FIXED == "fixed"
    assert RebalanceMode.DRIFT == "drift"


def test_sortino_denom_enum():
    assert SortinoDenom.FULL == "full"
    assert SortinoDenom.DOWNSIDE_ONLY == "downside_only"
