# Dashbordz

A local Streamlit dashboard that answers one question before you buy a stock or ETF:
**does it actually fit the portfolio you already hold at IBKR?**

It reads live positions from TWS or IB Gateway, fetches historical daily bars for every
holding plus the candidate and a benchmark (SPY), and computes a comprehensive set of
portfolio-fit metrics — correlation, beta, alpha, Sharpe, drawdown overlap, MCTR and more.
It also runs a what-if simulation showing how the portfolio's risk/return profile changes if
you add a given dollar amount or weight.

> **This tool is a personal portfolio analysis aid. It is NOT financial advice and depends
> on the accuracy and availability of IBKR market-data subscriptions.**

---

## Read-only guarantee

**This project never places, modifies, or cancels an order.**

The constraint is enforced at four independent layers so that no single bug can break it:

| Layer | Mechanism |
|---|---|
| **TWS server-side** | "Read-Only API" checkbox in TWS/Gateway — orders rejected regardless of what the code does |
| **`.claude/settings.json`** | Deny rules block any agent tool call that looks like order placement |
| **`.claude/hooks/no_orders.py`** | Pre-commit and pre-tool hook that rejects content containing order-placement API symbols |
| **`tests/test_readonly_guard.py`** | CI test that walks the source tree and fails if a forbidden symbol appears |

The app refuses to connect until `IB_READONLY_ACK=true` is set in `.env`, confirming that
the TWS Read-Only checkbox was actually ticked.

---

## What it computes

### Fit metrics (candidate vs your portfolio)

| Metric | What it tells you |
|---|---|
| **Correlation + CI** | How closely the candidate tracks your portfolio day-to-day |
| **Portfolio-relative alpha** | Does adding this asset raise your portfolio's attainable Sharpe? (decision-relevant alpha, not Jensen's) |
| **Appraisal ratio** | `alpha_annual / residual_vol_annual` — the single best "is it worth adding" number |
| **Max attainable Sharpe** | `sqrt(SR_portfolio² + AR²)` — theoretical ceiling after optimal blending |
| **Beta vs portfolio** | How much more/less it moves relative to your portfolio on an average day |
| **Downside beta** | Beta in the bottom 10% of portfolio-return days — reveals crash correlations that aggregate beta hides |
| **Asymmetry** | `beta_down - beta_up` — positive means it amplifies losses and hedges gains (bad diversifier) |
| **Drawdown overlap** | Jaccard similarity of drawdown periods; conditional rate P(candidate underwater \| portfolio underwater) |
| **Sector/asset-class overlap** | Label-based overlap with a confidence badge (low for broad ETFs, which have no look-through) |

### Portfolio risk (before and after)

| Metric | Convention |
|---|---|
| Annualised return | Geometric, 252 trading days |
| Annualised volatility | `std(ddof=1) * sqrt(252)` |
| Sharpe ratio | Excess return / std, annualised; NaN for zero-std series |
| Sortino ratio | Full-n denominator (Sortino's original) |
| Maximum drawdown | Peak-to-trough, with peak/trough/recovery dates |
| VaR / CVaR (95 %, 99 %) | Historical empirical; `np.quantile` linear interpolation; reported as positive loss |
| MCTR | Marginal contribution to risk; Euler identity `MCTR.sum() == portfolio_vol` |

### What-if simulation

Three funding modes for adding the candidate:

| Mode | How it works |
|---|---|
| **Pro-rata** (default) | Sell existing holdings proportionally; portfolio value unchanged; holding ratios preserved |
| **Idle cash** | Spend account cash; requires a `CASH` column earning `daily_rf`; portfolio value unchanged |
| **New cash** | External deposit; all existing weights diluted by `V / (V + amount)` |

The "trades" table in the UI is **display-only** and captioned *"THIS PLACES NO ORDERS"*.
The weight sweep (0 % → 50 %) plots the risk/return curve with the "no-harm range" shaded;
the in-sample Sharpe-maximising weight is labelled *"overfit; not advice"*.

---

## Requirements

- **Python 3.11 or 3.13** (3.14 works but some scientific-stack wheels may be missing on
  first install; use `py -3.13` on Windows)
- **TWS or IB Gateway** (paper account recommended; port 7497 for TWS paper)
- OR run in **mock / demo mode** with no IBKR connection at all

---

## Quick start — mock mode (no TWS needed)

```bash
# 1. Clone and create a virtualenv from Python 3.13
py -3.13 -m venv .venv
source .venv/Scripts/activate          # Git Bash on Windows

# 2. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 3. Install the read-only pre-commit hook
bash scripts/install_hooks.sh

# 4. Run the full test suite (no IBKR connection needed — all mocked)
python -m pytest -q

# 5. Launch the dashboard in demo mode (synthetic data)
BACKEND=mock streamlit run src/dashboard/app.py --server.address 127.0.0.1
```

Open `http://localhost:8501` in your browser.  The dashboard runs entirely on synthetic
GBM data — no TWS required, no real positions exposed.

---

## TWS / IB Gateway setup (live or paper account)

### 1. Enable the API in TWS

1. **Edit → Global Configuration → API → Settings**
2. ✅ Enable ActiveX and Socket Clients
3. Socket port: **7497** (paper TWS) or **4002** (paper Gateway)
4. Trusted IPs: `127.0.0.1`
5. ✅ **Read-Only API** ← mandatory — the app will not connect without it

| Mode | TWS | IB Gateway |
|---|---|---|
| Paper trading | **7497** | **4002** |
| Live trading | 7496 | 4001 |

> Use paper trading for initial setup. The live ports are accepted but the app logs a
> warning, and the TWS Read-Only API enforces server-side order rejection regardless.

### 2. Create `.env`

```bash
cp .env.example .env
```

Edit the values for your setup:

```ini
IB_HOST=127.0.0.1
IB_PORT=7497            # paper TWS
IB_CLIENT_ID=17         # must be unique across all connected clients
IB_ACCOUNT=             # leave blank to use the first account returned
IB_READONLY_ACK=true    # SET THIS after ticking the Read-Only API checkbox in TWS

BACKEND=ib_async        # ib_async | mock
PRICE_SOURCE=ibkr       # ibkr | yfinance
BENCHMARK=SPY
LOOKBACK_YEARS=3.0
RISK_FREE_RATE=0.04
BASE_CURRENCY=USD
CACHE_TTL_MINUTES=720
```

### 3. Launch

```bash
streamlit run src/dashboard/app.py --server.address 127.0.0.1
```

The sidebar shows a connection pill (backend version, host:port, **MOCK / PAPER / LIVE**
banner).  Tick the read-only acknowledgement checkbox in the sidebar, then click Connect.
The positions table should populate and match the NAV in TWS.

---

## Dashboard tabs

### Overview

- Positions table with weights, unrealised PnL, and excluded positions
- Weights treemap by symbol
- Synthetic cumulative return (FIXED-weight and buy-and-hold overlaid)
- Underwater (drawdown) chart

> **Look-ahead bias disclosure:** The FIXED-weight return reconstruction applies *today's*
> weights to all historical dates.  Return and Sharpe are biased upward — they are not a
> track record.  The trustworthy outputs are the before/after *deltas* and the risk numbers.

### Fit

- Headline tiles: correlation + CI, portfolio-relative alpha + t-stat, appraisal ratio,
  max attainable Sharpe; Jensen's alpha (vs SPY) in a separate clearly-labelled row
- Correlation heatmap of all holdings + candidate
- Per-holding table sorted by contribution-to-correlation
- Rolling 63-day correlation
- Downside-beta panel with asymmetry and co-negative rate
- Sector/asset-class overlap with confidence badge
- Drawdown episode overlap table

Every headline metric is shown with its confidence interval or t-statistic — alpha without
a t-stat is just noise.

### What-if

- Before/after/delta metric table (pct, ratio, USD, count units)
- Weight sweep scatter (risk vs return) with iso-Sharpe rays and no-harm range shaded
- MCTR before/after bar chart
- VaR/CVaR in dollars
- Display-only trades table

### Diagnostics

- `AlignmentReport.per_symbol`: coverage, first/last date, binding symbol
- Fetch report: cache-hit / topped-up / cold / failed per symbol
- Pacing stats (total wait, number of paced requests)
- `what_to_show_effective` per symbol (ADJUSTED_LAST vs TRADES fallback)
- Cache stats; backend info; warning log
- Returns export for hand-verification in a spreadsheet

---

## Performance and cold-start time

Historical data is cached in `%LOCALAPPDATA%\Dashbordz\cache` (outside OneDrive by
default, to avoid cloud-sync of holdings data and file-lock issues with atomic writes).

| Scenario | Typical time |
|---|---|
| Warm run (all cache hits) | < 5 s |
| Tail top-up (1 request per symbol) | ~10–30 s |
| Cold start, yfinance source | ~30 s (one bulk download) |
| Cold start, IBKR source, 20 symbols | ~11 min (66 requests > 60/10 min pacing limit) |

Use the **Quick-start (1 year)** button for the first run — 22 requests, ~30 seconds, gives
enough data for all metrics.  Progress is shown per symbol; an interrupted cold start
resumes from the cache on the next run.

---

## Changing the price source

| Source | Pros | Cons |
|---|---|---|
| **IBKR** (default) | Consistent with your fills; `ADJUSTED_LAST` total-return bars | Pacing limits; slow cold start |
| **yfinance** | Fast bulk download; free; no pacing | Not from your broker; `auto_adjust=True` |

Switch in the sidebar (or set `PRICE_SOURCE=yfinance` in `.env`).  The source is recorded
in the cache metadata and shown in Diagnostics — it is never silent.

> If `ADJUSTED_LAST` is unavailable for a symbol, the app falls back to `TRADES` (unadjusted).
> Over 3 years a 2%-yield holding's annualised return is understated ~2 pp and every
> alpha/Sharpe shifts.  The fallback is shown prominently in Diagnostics.

---

## Repository layout

```
config/
  settings.py           Frozen Settings dataclass, get_settings() singleton
  instruments.yaml      Fallback sector/asset-class map (bond funds, sector ETFs)

src/
  analytics/            Pure pandas/numpy/statsmodels — no IBKR, no Streamlit
    returns.py          Returns matrix, alignment, portfolio series
    risk_metrics.py     Sharpe, Sortino, drawdowns, VaR/CVaR, MCTR
    fit_metrics.py      Regressions, alpha variants, downside beta, overlap
    simulator.py        What-if weights, simulate(), sweep()
  data/
    cache.py            Parquet bar cache (atomic writes, staleness check)
    sources/
      ibkr_source.py    Paced, cache-integrated IBKR fetch
      yf_source.py      yfinance bulk fetch
  ibkr/
    _backend.py         Single import point for ib_async (no order types re-exported)
    connection.py       IBRuntime (dedicated asyncio thread), ReadOnlyIB proxy
    pacing.py           PacingGovernor (15 s identical, 6/2 s, 60/10 min rules)
    portfolio.py        Positions, weights, FX conversion, PortfolioSnapshot
    market_data.py      plan_requests(), fetch_bars()
    mock.py             MockIBAdapter — full app with no TWS connection
  dashboard/
    app.py              Streamlit entry point
    charts.py           Pure (data) → plotly.Figure functions (testable)
    components.py       Metric cards, interpret() one-liners, UI helpers

tests/                  221 tests; all pass without a live connection
  conftest.py           FakeBackend, deterministic RNG, no-socket guard
  test_returns.py       32 closed-form assertions on the returns layer
  test_risk_metrics.py  60 assertions (Euler identity, VaR pins, Sortino variants)
  test_fit_metrics.py   55 assertions (OLS exact fixture, downside-beta opposite-sign)
  test_simulator.py     36 assertions (pro-rata invariants, Treynor-Black ordering)
  test_settings.py      22 validator tests
  test_cache.py         Atomic writes, staleness, upsert
  test_pacing.py        Virtual-clock pacing schedule assertions
  test_ibkr_mocks.py    FakeBackend exercises real runtime and pacing code paths
  test_readonly_guard.py Architecture guard (runs in CI, no connection needed)
  test_end_to_end.py    Golden report on synthetic data (MockIBAdapter)

.claude/
  settings.json         Tool permission deny rules
  hooks/no_orders.py    Read-only content guard (PreToolUse + Stop + pre-commit)
  skills/               quant-metrics and ibkr-integration reference documents
  agents/               quant-reviewer and ibkr-mock-tester agent definitions
  commands/             /add-metric and /check-readonly slash commands

scripts/
  install_hooks.sh      Installs the pre-commit read-only guard into .git/hooks/
```

---

## Development

```bash
# Tests (no IBKR connection needed)
python -m pytest -q

# Lint and format
ruff check . && ruff format --check .

# Type-check (strict for src/analytics/, lenient for src/ibkr/)
mypy src config

# Manual read-only scan
python .claude/hooks/no_orders.py --scan --strict

# Check only staged changes (same as the pre-commit hook)
python .claude/hooks/no_orders.py --staged
```

CI runs on `{ubuntu-latest, windows-latest} × {Python 3.11, 3.13}` with a
`continue-on-error` 3.14 leg.  Windows is non-negotiable — it is the target platform
and where path/CRLF/`os.replace` bugs live.

### Adding a new metric

Use the `/add-metric` slash command from inside a Claude Code session.  It scaffolds
the function, a closed-form test, and a `SKILL.md` entry in one step.

---

## Conventions pinned by tests

Changing any of these invalidates cached comparisons and will break tests:

| Convention | Value |
|---|---|
| Trading days per year | 252 |
| Daily risk-free rate | `(1 + rf_annual)**(1/252) - 1` (geometric, not `rf/252`) |
| Alpha annualisation | Arithmetic: `alpha_daily * 252` |
| Return annualisation | Geometric: `(1+r).prod()**(252/n) - 1` |
| Volatility annualisation | `std(ddof=1) * sqrt(252)` |
| Degrees of freedom | `ddof=1` everywhere |
| Sortino denominator | Full-n (Sortino's original) |
| Returns type | Simple (not log): `r_p = Σ wᵢrᵢ` requires this |
| VaR/CVaR method | Historical empirical, `np.quantile` linear interpolation, positive loss |
| Downside-beta demeaning | Subset means (not full-sample) |
| Preferred price type | `ADJUSTED_LAST` (total return); `TRADES` fallback recorded in cache |

---

## Known limitations

- **Look-ahead bias:** The FIXED-weight portfolio reconstruction applies today's weights
  to all historical dates.  Absolute return and Sharpe levels are biased upward and are
  not a track record.  Use the before/after deltas and risk metrics as the primary output.

- **Statistical noise:** 756 daily observations (3 years) gives an annualised Sharpe
  standard error of ~0.58.  A Sharpe of 0.8 is statistically indistinguishable from 0.
  Alpha t-stats on a 15%-residual-vol candidate will typically be below 1.  Every headline
  metric is shown with its confidence interval.

- **ETF sector overlap** is a label match on the fund itself, not look-through holdings.
  For broad ETFs (SPY, QQQ) this is near-useless.  Use the returns-based
  `contribution_to_corr` column as the real overlap measure.

- **Single account, single currency base** (multi-currency is FX-converted via IBKR daily
  bars).

- **Local only:** one `st.cache_resource` connection is shared across browser sessions.
  The README pins `--server.address 127.0.0.1`; anyone who can reach the app sees the
  portfolio.

- **Delayed vs real-time data** depends on your IBKR market-data subscriptions.

---

## Roadmap

- [ ] Dashboard UI (Commit 12) and end-to-end golden test (Commit 13)
- [ ] GitHub Actions CI (Commit 14)
- [ ] Look-through ETF holdings (requires a holdings API or manual YAML)
- [ ] Fama-French three-factor attribution
- [ ] Rolling-window fit metrics
- [ ] Delta-adjusted options handling
- [ ] Multi-account aggregation
- [ ] Intraday bars

---

## Disclaimer

This tool is a personal portfolio analysis aid built for educational and informational
purposes only.  It is not financial advice.  Past simulated metrics are not indicative
of future results.  Consult a qualified financial advisor before making investment decisions.
