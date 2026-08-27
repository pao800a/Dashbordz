# IBKR / ib_async Integration Reference Skill

**When to load:** Before implementing or reviewing any file in `src/ibkr/` or
`src/data/sources/ibkr_source.py`.  
**Purpose:** Capture IBKR-specific operational knowledge so gotchas are not
relearned or gotten wrong in later sessions.

---

## 0. Library: ib_async, not ib_insync

| Property | `ib_insync` 0.9.86 | `ib_async` 2.1.0 |
|---|---|---|
| Status | **Unmaintained** (original author passed away 2024) | Active maintenance |
| `requires_python` | `>=3.6` (classifiers stop at 3.11) | `>=3.10` (through 3.14) |
| Import | `from ib_insync import *` | `from ib_async import *` |
| API surface | original | **identical** — same class and method names |
| `nest_asyncio` | **Required** | Not needed |

**This project uses `ib_async`.**  The `ib_insync` fallback exists in
`requirements-insync.txt` but is NOT supported on Python 3.12+.

The single import point is `src/ibkr/_backend.py`.  No other module imports
`ib_async` or `ib_insync` directly — enforced by `tests/test_readonly_guard.py`.

---

## 1. Event-loop architecture

**Problem:** Streamlit runs the script body in a worker thread that has no asyncio
event loop.  `ib_async` (like `ib_insync`) uses asyncio internally and binds its
`IB` object to the loop it was created on.  On a Streamlit rerun the script runs in
a *new* thread — the old loop is gone, and callbacks never fire.

**Solution used in this project: one dedicated daemon event-loop thread.**

```python
class IBRuntime:
    def start(self):
        self._loop = asyncio.new_event_loop()
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def _run(self):
        asyncio.set_event_loop(self._loop)   # CRITICAL: set inside the thread
        self._loop.run_forever()

    def submit(self, coro, timeout=60.0):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)
```

The `IB` object is **constructed inside a coroutine submitted to that loop** (not in the
Streamlit thread).  The runtime is cached with `@st.cache_resource` so it survives reruns.

**Why NOT `util.startLoop()` / `nest_asyncio`:**
- `startLoop()` calls `nest_asyncio.apply()`, which globally patches the asyncio policy.
- Streamlit's Tornado server also owns a loop in the main thread; patching re-entrancy
  there causes deadlocks and "event loop already running" errors.
- Even if it works, the `IB` object binds to the loop at construction time; after a rerun
  (new thread), `reqHistoricalDataAsync` silently hangs until timeout.

---

## 2. Ports

| Mode | TWS | IB Gateway |
|---|---|---|
| **Paper trading** | **7497** | **4002** |
| **Live trading** | 7496 | 4001 |

Default in `.env.example` is `7497` (TWS paper).  The app warns when a live port is used.

---

## 3. Enabling the API in TWS / IB Gateway

1. TWS → **Edit** → **Global Configuration** → **API** → **Settings**
2. Tick **"Enable ActiveX and Socket Clients"**
3. Set **Socket port** to 7497 (paper) or 7496 (live)
4. Add `127.0.0.1` to **Trusted IP Addresses**
5. Tick **"Read-Only API"** ← **MANDATORY for this project** (server-side enforcement)
6. Set a unique **clientId** (default 17; increment if you get error 326)

---

## 4. Historical data pacing rules (source: IBKR published docs)

Violating these triggers error 162 (`pacing violation`), which causes a delay before
the request can be retried.

| Rule | Limit |
|---|---|
| Identical request | Not within **15 seconds** |
| Same contract/exchange/tick-type | < **6 requests per 2 seconds** |
| Total requests | ≤ **60 per any 10-minute window** |
| BID_ASK requests | Count as **2** requests each |
| Simultaneous open requests | ≤ **50** (this project caps at 5) |
| Daily bars older than 6 months | Bars ≤ 30 seconds unavailable |
| Max duration per request | `1 Y` for 1-day bars |

**"Identical request"** fingerprint = `(con_id, bar_size, what_to_show, use_rth, end_date_time, duration)`.

**Cold-start cost:** 20 holdings + 1 candidate + 1 benchmark = 22 symbols × 3 year-chunks =
**66 requests**, which exceeds the 60/10-min limit.  Expect ~11 minutes on first run.
Subsequent runs cost 1 request per symbol (incremental top-up).

---

## 5. Error codes

### Connection errors

| Code | Message | Action |
|---|---|---|
| 502 | "Couldn't connect to TWS. Confirm that 'Enable ActiveX and Socket Clients' is enabled and connection port is the same as 'Socket Port'..." | TWS not running, API not enabled, or wrong port |
| 504 | "Not connected." | Attempt made before connect() or after disconnect |
| 326 | "Client id is already in use" | Increment `IB_CLIENT_ID` in .env |
| 1100 | "Connectivity between IB and the TWS has been lost." | Internet/server reset; **invalidate all in-memory caches, show banner** |
| 1101 | "Connectivity between IB and TWS has been restored- data lost." | Re-subscribe to all market data requests |
| 1102 | "Connectivity between IB and TWS has been restored- data maintained." | Normal reconnect; clear the 1100 banner |

### Historical data errors

| Code | Message | Action |
|---|---|---|
| 162 | "Historical market data Service error message." | May contain "pacing violation" → sleep + retry; or "no data" → no bars available |
| 165 | "Historical market Data Service query message." | Similar to 162; retry |
| 322 | "Server error when processing an API client request." | Retry with backoff |
| 420 | "Invalid real-time query." | Related to pacing violations |

### Market data subscription errors

| Code | Message | Action |
|---|---|---|
| 354 | "Not subscribed to requested market data." | User lacks live data subscription; try `reqMarketDataType(3)` for delayed |
| 10167 | Delayed market data displayed | Informational — log only |
| 10168 | Delayed market data not enabled | Call `reqMarketDataType(3)` |
| 10197 | "No market data during competing session" | Paper and live sessions competing; prefer live |

### Informational codes (NOT errors — log at DEBUG only)

| Codes |
|---|
| 2104, 2106, 2107, 2108, 2119, 2158 |

These arrive on `errorEvent` whenever a data farm connects or disconnects.  They must be
filtered out of the UI error feed.

### Other

| Code | Message |
|---|---|
| 200 | "No security definition has been found for the request." → `IBKRContractNotFound` |
| 321 | "Server error when validating an API client request." |

---

## 6. reqMarketDataType

```python
ib.reqMarketDataType(3)   # 3 = delayed (free, no subscription needed)
                           # 1 = live (requires subscription)
                           # 2 = frozen (last available)
                           # 4 = delayed-frozen
```

Always call this on connect before any `reqHistoricalData`.  `market_data_type=3` is the
default in `Settings`; live accounts with subscriptions can override to `1`.

---

## 7. Contract qualification

```python
contract = Stock("AAPL", "SMART", "USD")
contracts = await ib.qualifyContractsAsync(contract)
if not contracts:
    raise IBKRContractNotFound("AAPL")
qualified = contracts[0]
```

`SMART` routing + specifying `primaryExchange` disambiguates dual-listed or
similarly-named symbols (e.g. `SMART` + `primaryExchange="NASDAQ"` for US names).
`qualifyContractsAsync` fills in `conId` and `primaryExchange`; use the returned
contract for all subsequent requests — never the unqualified one.

---

## 8. reqHistoricalDataAsync — key parameters

```python
bars = await ib.reqHistoricalDataAsync(
    contract,
    endDateTime="",          # "" = now; or "YYYYMMDD HH:MM:SS UTC"
    durationStr="1 Y",       # e.g. "3 Y", "6 M", "20 D"
    barSizeSetting="1 day",
    whatToShow="ADJUSTED_LAST",  # preferred (total return incl. dividends)
    useRTH=True,
    formatDate=1,
    keepUpToDate=False,
)
```

- `ADJUSTED_LAST` includes dividend adjustments.  On error 162/165 fall back to `TRADES`
  and record `what_to_show_effective="TRADES"` in cache meta — this is NOT silent.
- `keepUpToDate=False` always for historical snapshots.
- `util.df(bars)` converts `BarDataList` to a `pd.DataFrame` with columns
  `[date, open, high, low, close, volume, average, barCount]`.

---

## 9. ib.portfolio() vs ib.positions()

| Method | Returns | Has market price? | Has P&L? |
|---|---|---|---|
| `ib.positions()` | `list[Position]` — position + avg cost only | No | No |
| `ib.portfolio()` | `list[PortfolioItem]` — full snapshot | Yes | Yes |

**Always use `ib.portfolio()`** for this project (we need market values for weights).
With multiple accounts, pass `account=` to `accountSummaryAsync` and wait for the
account-update subscription to populate; guard with a timeout.

---

## 10. clientId uniqueness

Each simultaneously-connected client must use a unique `clientId`.  Running two sessions
with the same `clientId` gives error 326 ("Client id is already in use").
Default is 17; override with `IB_CLIENT_ID` in `.env`.

---

## 11. Read-only API reminder

This project's #1 safeguard is **not code** — it is the "Read-Only API" checkbox in
TWS/Gateway.  Server-side enforcement means order messages are rejected regardless of
what the application code does.  The checkbox is in:

TWS → Edit → Global Configuration → API → Settings → "Read-Only API"

Set `IB_READONLY_ACK=true` in `.env` only after confirming the checkbox is ticked.
