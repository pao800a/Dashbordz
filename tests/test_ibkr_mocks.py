"""
Tests for the IBKR backend seam and mock adapter.

These tests exercise:
- IBRuntime (dedicated asyncio thread)
- ReadOnlyIB proxy (forbidden method blocking)
- MockIBAdapter (synthetic data, full IBKRAdapter protocol)
- load_backend() dispatch

No live IBKR connection is required.  The @pytest.mark.live tests are deselected
by default (see pyproject.toml addopts).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pandas as pd
import pytest

from src.ibkr._backend import HAS_IB_ASYNC, load_backend
from src.ibkr.connection import (
    ConnectionInfo,
    HistRequest,
    IBRuntime,
    ReadOnlyIB,
    ReadOnlyViolation,
)
from src.ibkr.mock import MockIBAdapter


# ── IBRuntime tests ───────────────────────────────────────────────────────────


@pytest.fixture()
def runtime():
    rt = IBRuntime()
    rt.start()
    yield rt
    rt.stop()
    # Wait for the thread to exit and close the loop to avoid ResourceWarning
    if rt._thread is not None:
        rt._thread.join(timeout=2.0)
    if rt._loop is not None and not rt._loop.is_closed():
        rt._loop.close()


class TestIBRuntime:
    def test_start_creates_daemon_thread(self, runtime):
        assert runtime._thread is not None
        assert runtime._thread.is_alive()
        assert runtime._thread.daemon

    def test_idempotent_start(self, runtime):
        t1 = runtime._thread
        runtime.start()          # second call should be a no-op
        assert runtime._thread is t1

    def test_submit_simple_coroutine(self, runtime):
        async def add(a, b):
            return a + b

        result = runtime.submit(add(3, 4))
        assert result == 7

    def test_submit_runs_on_correct_loop(self, runtime):
        """The coroutine's loop must be the runtime loop, not the calling thread."""
        async def get_loop_id():
            return id(asyncio.get_event_loop())

        result = runtime.submit(get_loop_id())
        assert result == id(runtime._loop)

    def test_submit_from_multiple_threads(self, runtime):
        results = []
        errors = []

        async def slow_add(a, b):
            await asyncio.sleep(0.01)
            return a + b

        def worker(a, b):
            try:
                results.append(runtime.submit(slow_add(a, b)))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i, i)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors
        assert sorted(results) == [0, 2, 4, 6, 8]

    def test_submit_propagates_exception(self, runtime):
        async def boom():
            raise ValueError("synthetic error")

        with pytest.raises(ValueError, match="synthetic error"):
            runtime.submit(boom())


# ── ReadOnlyIB proxy tests ────────────────────────────────────────────────────


class _FakeIB:
    """Minimal stand-in for the IB class from ib_async."""

    def __init__(self):
        self.connected = True

    def isConnected(self):
        return self.connected

    def openOrders(self):          # readonly-guard: allow
        return []

    def reqOpenOrders(self):       # readonly-guard: allow
        return []

    def orders(self):              # readonly-guard: allow
        return []

    def trades(self):              # readonly-guard: allow
        return []


class TestReadOnlyIB:
    def setup_method(self):
        self.fake = _FakeIB()
        self.proxy = ReadOnlyIB(self.fake)

    def test_allowed_read_methods_pass_through(self):
        assert self.proxy.openOrders() == []         # readonly-guard: allow
        assert self.proxy.orders() == []              # readonly-guard: allow
        assert self.proxy.trades() == []              # readonly-guard: allow

    def test_regular_attribute_passes_through(self):
        assert self.proxy.isConnected() is True

    def test_place_order_blocked(self):              # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation, match="read-only"):
            _ = self.proxy.placeOrder               # readonly-guard: allow

    def test_cancel_order_blocked(self):             # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation):
            _ = self.proxy.cancelOrder              # readonly-guard: allow

    def test_req_global_cancel_blocked(self):        # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation):
            _ = self.proxy.reqGlobalCancel          # readonly-guard: allow

    def test_what_if_order_blocked(self):            # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation):
            _ = self.proxy.whatIfOrder              # readonly-guard: allow

    def test_exercise_options_blocked(self):         # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation):
            _ = self.proxy.exerciseOptions          # readonly-guard: allow

    def test_req_ids_blocked(self):                  # readonly-guard: allow
        with pytest.raises(ReadOnlyViolation):
            _ = self.proxy.reqIds                   # readonly-guard: allow

    def test_setattr_blocked(self):
        with pytest.raises(ReadOnlyViolation):
            self.proxy.connected = False  # type: ignore[misc]

    def test_unknown_attribute_raises_attribute_error(self):
        with pytest.raises(AttributeError):
            _ = self.proxy.nonExistentMethod


# ── MockIBAdapter tests ───────────────────────────────────────────────────────


class TestMockIBAdapter:
    def setup_method(self):
        self.adapter = MockIBAdapter(seed=42)
        self.info = self.adapter.connect()

    def test_connect_returns_connection_info(self):
        assert isinstance(self.info, ConnectionInfo)
        assert self.info.backend == "mock"
        assert self.info.is_paper is True
        assert self.info.readonly_acknowledged is True

    def test_is_connected_after_connect(self):
        assert self.adapter.is_connected() is True

    def test_disconnect(self):
        self.adapter.disconnect()
        assert self.adapter.is_connected() is False

    def test_positions_returns_dataframe(self):
        df = self.adapter.positions()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "market_value" in df.columns
        assert "position" in df.columns

    def test_positions_index_is_symbol(self):
        df = self.adapter.positions()
        assert df.index.name == "symbol"
        assert "AAPL" in df.index

    def test_positions_market_values_positive(self):
        df = self.adapter.positions()
        assert (df["market_value"] > 0).all()

    def test_account_summary_returns_dataframe(self):
        df = self.adapter.account_summary()
        assert isinstance(df, pd.DataFrame)
        tags = df["tag"].tolist()
        assert "NetLiquidation" in tags
        assert "TotalCashValue" in tags

    def test_qualify_returns_specs(self):
        specs = [{"symbol": "AAPL", "sec_type": "STK"}, {"symbol": "SPY", "sec_type": "ETF"}]
        result = self.adapter.qualify(specs)
        assert len(result) == 2
        syms = [r["symbol"] for r in result]
        assert "AAPL" in syms
        assert "SPY" in syms

    def test_qualify_unknown_symbol_still_returns(self):
        result = self.adapter.qualify([{"symbol": "ZZZZ"}])
        assert len(result) == 1
        assert result[0]["symbol"] == "ZZZZ"

    def test_historical_bars_returns_dataframe(self):
        req = HistRequest(
            symbol="AAPL",
            con_id=None,
            end_date_time="",
            duration_str="1 Y",
            bar_size_setting="1 day",
            what_to_show="ADJUSTED_LAST",
            use_rth=True,
        )
        df = self.adapter.historical_bars(req)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_historical_bars_has_required_columns(self):
        req = HistRequest(
            symbol="MSFT",
            con_id=None,
            end_date_time="",
            duration_str="1 Y",
            bar_size_setting="1 day",
            what_to_show="ADJUSTED_LAST",
            use_rth=True,
        )
        df = self.adapter.historical_bars(req)
        for col in ("open", "high", "low", "close", "volume"):
            assert col in df.columns, f"missing column: {col}"

    def test_historical_bars_index_is_datetime(self):
        req = HistRequest(
            symbol="SPY",
            con_id=None,
            end_date_time="",
            duration_str="1 Y",
            bar_size_setting="1 day",
            what_to_show="ADJUSTED_LAST",
            use_rth=True,
        )
        df = self.adapter.historical_bars(req)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.tz is None

    def test_historical_bars_sorted_ascending(self):
        req = HistRequest(
            symbol="GOOGL",
            con_id=None,
            end_date_time="",
            duration_str="1 Y",
            bar_size_setting="1 day",
            what_to_show="ADJUSTED_LAST",
            use_rth=True,
        )
        df = self.adapter.historical_bars(req)
        assert df.index.is_monotonic_increasing

    def test_historical_bars_deterministic(self):
        """Same seed → same bars."""
        req = HistRequest(
            symbol="AMZN",
            con_id=None,
            end_date_time="",
            duration_str="3 M",
            bar_size_setting="1 day",
            what_to_show="ADJUSTED_LAST",
            use_rth=True,
        )
        a = MockIBAdapter(seed=42).historical_bars(req)
        b = MockIBAdapter(seed=42).historical_bars(req)
        pd.testing.assert_frame_equal(a, b)

    def test_historical_bars_different_symbols_differ(self):
        def get(sym):
            req = HistRequest(
                symbol=sym,
                con_id=None,
                end_date_time="",
                duration_str="1 Y",
                bar_size_setting="1 day",
                what_to_show="ADJUSTED_LAST",
                use_rth=True,
            )
            return self.adapter.historical_bars(req)

        aapl = get("AAPL")
        msft = get("MSFT")
        assert not aapl["close"].equals(msft["close"])

    def test_contract_details_returns_dict(self):
        d = self.adapter.contract_details({"symbol": "AAPL", "sec_type": "STK"})
        assert isinstance(d, dict)
        assert "long_name" in d
        assert "industry" in d
        assert "con_id" in d

    def test_contract_details_unknown_symbol_returns_empty_strings(self):
        d = self.adapter.contract_details({"symbol": "ZZZZ"})
        assert isinstance(d, dict)
        assert d.get("industry") == ""

    def test_duration_parsing_year(self):
        assert MockIBAdapter._duration_to_days("1 Y") == 365

    def test_duration_parsing_month(self):
        assert MockIBAdapter._duration_to_days("3 M") == 90

    def test_duration_parsing_days(self):
        assert MockIBAdapter._duration_to_days("30 D") == 30


# ── load_backend dispatch tests ───────────────────────────────────────────────


class TestLoadBackend:
    def test_load_mock_returns_mock_class(self):
        cls = load_backend("mock")
        assert cls is MockIBAdapter

    def test_mock_class_instantiatable(self):
        cls = load_backend("mock")
        inst = cls()
        assert isinstance(inst, MockIBAdapter)

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            load_backend("nonexistent_backend")

    def test_ib_async_requires_package(self):
        if HAS_IB_ASYNC:
            pytest.skip("ib_async is installed — this test only applies when it's absent")
        with pytest.raises(ImportError, match="ib_async is not installed"):
            load_backend("ib_async")

    def test_mock_adapter_has_no_order_symbols(self):
        """dir(MockIBAdapter) must not expose forbidden order-placement names."""
        # readonly-guard: allow — we are asserting ABSENCE of these names
        forbidden = {"placeOrder", "cancelOrder", "reqGlobalCancel",  # readonly-guard: allow
                     "whatIfOrder", "exerciseOptions"}                  # readonly-guard: allow
        mock_attrs = set(dir(MockIBAdapter()))
        overlap = forbidden & mock_attrs
        assert not overlap, f"MockIBAdapter exposes forbidden methods: {overlap}"
