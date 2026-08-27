"""
IBKR connection runtime and adapter protocol.

Architecture: one dedicated asyncio event-loop thread (IBRuntime) is created
once and reused across all Streamlit reruns.  The IB instance is constructed
*inside* a coroutine submitted to that loop, ensuring it always binds to the
correct loop.  Streamlit worker threads call ``runtime.submit(coro)`` which
marshals work via ``asyncio.run_coroutine_threadsafe``.

This avoids ``nest_asyncio``/``util.startLoop()`` which are fragile in
Streamlit's multi-rerun architecture (new thread each run, Tornado loop in
main thread).

Public surface: IBKRAdapter Protocol + ConnectionInfo.  No ib_async types
cross the boundary — the adapter returns plain dataclasses and DataFrames.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from typing import Any, Coroutine, Protocol, TypeVar

import pandas as pd

log = logging.getLogger(__name__)

T = TypeVar("T")


# ── Exceptions ────────────────────────────────────────────────────────────────


class ReadOnlyViolation(RuntimeError):
    """Raised when code attempts to call an order-placement method."""


class IBKRConnectionError(RuntimeError):
    """Raised when TWS/Gateway is not reachable or not configured."""


class IBKRTimeoutError(IBKRConnectionError):
    """Raised when a request to IBKR exceeds the timeout."""


# ── Data contracts ────────────────────────────────────────────────────────────


@dataclass
class ConnectionInfo:
    """Metadata about the current IBKR connection."""

    backend: str
    backend_version: str
    host: str
    port: int
    client_id: int
    server_version: str
    accounts: list[str]
    is_paper: bool
    readonly_acknowledged: bool


@dataclass
class HistRequest:
    """Parameters for one IBKR historical-data request."""

    symbol: str
    con_id: int | None
    end_date_time: str          # "" for current, or "YYYYMMDD HH:MM:SS UTC"
    duration_str: str           # e.g. "1 Y"
    bar_size_setting: str       # e.g. "1 day"
    what_to_show: str           # e.g. "ADJUSTED_LAST"
    use_rth: bool


# ── IBKRAdapter Protocol ──────────────────────────────────────────────────────


class IBKRAdapter(Protocol):
    """Synchronous interface to IBKR (or the mock).

    Every method is synchronous from the caller's perspective; implementations
    may run async code internally via a background event loop.
    """

    def connect(self) -> ConnectionInfo: ...
    def disconnect(self) -> None: ...
    def is_connected(self) -> bool: ...
    def positions(self) -> pd.DataFrame: ...
    def account_summary(self) -> pd.DataFrame: ...
    def qualify(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]: ...
    def historical_bars(self, req: HistRequest) -> pd.DataFrame: ...
    def contract_details(self, ref: dict[str, Any]) -> dict[str, Any]: ...


# ── ReadOnlyIB proxy ──────────────────────────────────────────────────────────

# These are read-only methods that are genuinely useful — they read existing
# orders but cannot place new ones.
_ALLOWED_ORDER_READS = {  # readonly-guard: allow
    "openOrders",
    "reqOpenOrders",
    "reqAllOpenOrders",
    "reqCompletedOrders",
    "orders",
    "trades",
}


class ReadOnlyIB:
    """Attribute-level proxy around an IB instance.

    Any attempt to access a forbidden method raises ReadOnlyViolation.
    ``__setattr__`` is blocked entirely.  This class IS the read-only guard —
    all references to forbidden method names below require the allow annotation.
    """

    # readonly-guard: allow — this class is the runtime enforcement layer
    _FORBIDDEN = frozenset([
        "placeOrder",       # readonly-guard: allow
        "placeOrderAsync",  # readonly-guard: allow
        "cancelOrder",      # readonly-guard: allow
        "cancelOrderAsync", # readonly-guard: allow
        "reqGlobalCancel",  # readonly-guard: allow
        "whatIfOrder",      # readonly-guard: allow
        "whatIfOrderAsync", # readonly-guard: allow
        "exerciseOptions",  # readonly-guard: allow
        "reqIds",           # readonly-guard: allow
    ])

    def __init__(self, ib: Any) -> None:
        object.__setattr__(self, "_ib", ib)

    def __getattr__(self, name: str) -> Any:
        if name in ReadOnlyIB._FORBIDDEN:
            raise ReadOnlyViolation(
                f"Attempted to call {name!r} — this project is read-only. "
                "Set IB_READONLY_ACK=true only after enabling the TWS Read-Only API."
            )
        return getattr(object.__getattribute__(self, "_ib"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise ReadOnlyViolation(
            f"Attempted to set {name!r} on IB — direct attribute writes are blocked."
        )


# ── IBRuntime — dedicated event-loop thread ────────────────────────────────────


class IBRuntime:
    """One asyncio event loop running on a daemon thread.

    The IB instance is created inside the loop thread so it always binds to
    the correct loop.  Streamlit worker threads call ``submit(coro)`` which
    marshals coroutines via ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    def start(self) -> None:
        """Start the background event-loop thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_forever,
            daemon=True,
            name="IBRuntime",
        )
        self._thread.start()
        self._started.wait(timeout=5.0)

    def _run_forever(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()  # type: ignore[union-attr]

    def stop(self) -> None:
        """Signal the event loop to stop."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)

    def submit(self, coro: Coroutine[Any, Any, T], timeout: float = 30.0) -> T:
        """Run *coro* on the IBRuntime loop and block until it returns.

        Args:
            coro: Awaitable to execute.
            timeout: Seconds to wait (default 30).

        Returns:
            The coroutine's return value.

        Raises:
            IBKRTimeoutError: If the coroutine does not complete within ``timeout``.
        """
        if self._loop is None:
            self.start()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)  # type: ignore[arg-type]
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            raise IBKRTimeoutError(
                f"IBKR request timed out after {timeout}s"
            ) from exc


# ── AsyncIBAdapter — real IBKR implementation ─────────────────────────────────


class AsyncIBAdapter:
    """IBKRAdapter implementation backed by ib_async.

    Constructed once and cached in Streamlit via ``@st.cache_resource``.
    """

    def __init__(
        self,
        host: str,
        port: int,
        client_id: int,
        *,
        readonly_ack: bool = False,
        connect_timeout: float = 10.0,
        request_timeout: float = 60.0,
    ) -> None:
        from src.ibkr._backend import require_ib_async
        require_ib_async()

        self._host = host
        self._port = port
        self._client_id = client_id
        self._readonly_ack = readonly_ack
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout
        self._runtime = IBRuntime()
        self._ib: Any = None
        self._runtime.start()

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> ConnectionInfo:
        from src.ibkr._backend import IB, require_ib_async
        require_ib_async()

        async def _connect() -> ConnectionInfo:
            # Disconnect any previous IB instance so its socket is freed before retrying
            if self._ib is not None:
                try:
                    raw = object.__getattribute__(self._ib, "_ib")
                    raw.disconnect()
                except Exception:
                    pass
                self._ib = None

            ib = IB()
            try:
                await ib.connectAsync(
                    self._host,
                    self._port,
                    clientId=self._client_id,
                    timeout=self._connect_timeout,
                    readonly=True,  # prevents the order-ID handshake step that TWS blocks in Read-Only API mode  # readonly-guard: allow
                )
            except Exception as exc:
                raise IBKRConnectionError(
                    f"Could not connect to TWS/Gateway at {self._host}:{self._port}. "
                    f"Ensure TWS is running and the API is enabled. ({exc})"
                ) from exc

            self._ib = ReadOnlyIB(ib)
            accounts = list(ib.managedAccounts())
            is_paper = self._port in (7497, 4002)

            # serverVersion is on the internal client object in ib_async
            try:
                server_ver = str(ib.client.serverVersion())
            except Exception:
                server_ver = "unknown"

            return ConnectionInfo(
                backend="ib_async",
                backend_version=self._ib_async_version(),
                host=self._host,
                port=self._port,
                client_id=self._client_id,
                server_version=server_ver,
                accounts=accounts,
                is_paper=is_paper,
                readonly_acknowledged=self._readonly_ack,
            )

        return self._runtime.submit(_connect(), timeout=self._connect_timeout + 5)

    def disconnect(self) -> None:
        if self._ib is not None:
            try:
                self._runtime.submit(
                    self._ib._ib.disconnectAsync(), timeout=5.0  # type: ignore[attr-defined]
                )
            except Exception:
                pass
            self._ib = None

    def is_connected(self) -> bool:
        if self._ib is None:
            return False
        try:
            return bool(self._ib.isConnected())
        except Exception:
            return False

    @staticmethod
    def _ib_async_version() -> str:
        try:
            import importlib.metadata
            return importlib.metadata.version("ib_async")
        except Exception:
            return "unknown"

    # ── Data methods ──────────────────────────────────────────────────────────

    def positions(self) -> pd.DataFrame:
        """Fetch positions directly from ib_async (no portfolio.py delegation)."""
        async def _fetch() -> pd.DataFrame:
            raw_positions = await self._ib.reqPositionsAsync()
            if not raw_positions:
                return pd.DataFrame()

            # Try portfolio() for market values (populated after account update subscription)
            portfolio_items = {
                item.contract.symbol: item
                for item in (self._ib.portfolio() or [])
            }

            rows = []
            for p in raw_positions:
                c = p.contract
                sym = c.symbol
                item = portfolio_items.get(sym)
                mkt_price = item.marketPrice if item else float("nan")
                mkt_val   = item.marketValue if item else p.position * p.avgCost
                unreal    = item.unrealizedPNL if item else float("nan")
                real      = item.realizedPNL if item else float("nan")
                rows.append({
                    "symbol":             sym,
                    "con_id":             c.conId,
                    "sec_type":           c.secType,
                    "stock_type":         getattr(c, "stockType", ""),
                    "currency":           c.currency,
                    "exchange":           c.exchange,
                    "primary_exchange":   getattr(c, "primaryExch", ""),
                    "local_symbol":       getattr(c, "localSymbol", sym),
                    "multiplier":         float(c.multiplier) if c.multiplier else 1.0,
                    "position":           p.position,
                    "avg_cost":           p.avgCost,
                    "market_price":       mkt_price,
                    "market_value":       mkt_val,
                    "market_value_base":  mkt_val,   # FX conversion handled later if needed
                    "unrealized_pnl":     unreal,
                    "realized_pnl":       real,
                    "account":            p.account,
                })

            if not rows:
                return pd.DataFrame()
            df = pd.DataFrame(rows).set_index("symbol")
            df = df[~df.index.duplicated(keep="first")]
            return df

        return self._runtime.submit(_fetch(), timeout=self._request_timeout)

    def account_summary(self) -> pd.DataFrame:
        """Fetch account summary tags directly from ib_async."""
        async def _fetch() -> pd.DataFrame:
            tags = "NetLiquidation,TotalCashValue,AvailableFunds,GrossPositionValue"
            items = await self._ib.reqAccountSummaryAsync(groupName="All", tags=tags)
            if not items:
                return pd.DataFrame()
            rows = [
                {"account": v.account, "tag": v.tag, "value": v.value, "currency": v.currency}
                for v in items
            ]
            return pd.DataFrame(rows)

        return self._runtime.submit(_fetch(), timeout=self._request_timeout)

    def qualify(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from src.ibkr._backend import Stock, Contract, require_ib_async
        require_ib_async()

        async def _qualify() -> list[dict[str, Any]]:
            contracts = []
            for spec in specs:
                if spec.get("sec_type", "STK") == "STK":
                    c = Stock(
                        spec["symbol"],
                        spec.get("exchange", "SMART"),
                        spec.get("currency", "USD"),
                    )
                else:
                    c = Contract(
                        symbol=spec["symbol"],
                        secType=spec.get("sec_type", "STK"),
                        exchange=spec.get("exchange", "SMART"),
                        currency=spec.get("currency", "USD"),
                    )
                contracts.append(c)

            qualified = await self._ib.qualifyContractsAsync(*contracts)
            return [
                {
                    "symbol": c.symbol,
                    "con_id": c.conId,
                    "sec_type": c.secType,
                    "currency": c.currency,
                    "exchange": c.exchange,
                    "primary_exchange": c.primaryExch,
                }
                for c in qualified
            ]

        return self._runtime.submit(_qualify(), timeout=self._request_timeout)

    def historical_bars(self, req: HistRequest) -> pd.DataFrame:
        from src.ibkr._backend import Contract, require_ib_async
        require_ib_async()

        async def _fetch() -> pd.DataFrame:
            contract = Contract(conId=req.con_id) if req.con_id else Contract(symbol=req.symbol)
            bars = await self._ib.reqHistoricalDataAsync(
                contract,
                endDateTime=req.end_date_time,
                durationStr=req.duration_str,
                barSizeSetting=req.bar_size_setting,
                whatToShow=req.what_to_show,
                useRTH=req.use_rth,
                keepUpToDate=False,
            )
            if not bars:
                return pd.DataFrame()

            records = [
                {
                    "date": pd.Timestamp(b.date),
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": float(b.volume) if b.volume != -1 else float("nan"),
                    "average": getattr(b, "average", float("nan")),
                    "bar_count": float(getattr(b, "barCount", float("nan"))),
                }
                for b in bars
            ]
            df = pd.DataFrame(records).set_index("date")
            df.index = pd.to_datetime(df.index).normalize()
            df.index.name = "date"
            return df

        return self._runtime.submit(_fetch(), timeout=self._request_timeout)

    def contract_details(self, ref: dict[str, Any]) -> dict[str, Any]:
        from src.ibkr._backend import Contract, require_ib_async
        require_ib_async()

        async def _details() -> dict[str, Any]:
            contract = Contract(
                symbol=ref.get("symbol", ""),
                secType=ref.get("sec_type", "STK"),
                exchange=ref.get("exchange", "SMART"),
                currency=ref.get("currency", "USD"),
            )
            details_list = await self._ib.reqContractDetailsAsync(contract)
            if not details_list:
                return {}
            d = details_list[0]
            return {
                "long_name": d.longName,
                "industry": d.industry,
                "category": d.category,
                "subcategory": d.subcategory,
                "con_id": d.contract.conId,
            }

        return self._runtime.submit(_details(), timeout=self._request_timeout)
