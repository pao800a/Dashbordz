# Dashbordz — CLAUDE.md

## ⚠️ MOST IMPORTANT RULE: This project is READ-ONLY

**This project must NEVER place, modify, or cancel any order with IBKR.**
It is a read-only portfolio analysis and "what-if" simulation tool.
This constraint is enforced at four independent layers:

1. **TWS/Gateway "Read-Only API" checkbox** — server-side; orders rejected regardless
   of what the code does.  The app refuses to connect until `IB_READONLY_ACK=true` is
   set in `.env`, confirming the checkbox was ticked.
2. **`.claude/settings.json`** — `permissions.deny` rules block any tool call that looks
   like order placement or `.env` access.
3. **`.claude/hooks/no_orders.py`** — `PreToolUse` hook that blocks writes containing
   order-placement API calls; `Stop` hook scans the tree before ending a turn.
   A `pre-commit` git hook (installed by `scripts/install_hooks.sh`) scans staged diffs.
4. **`tests/test_readonly_guard.py`** — runs in CI; fails if any forbidden symbol
   appears in `src/` or `config/`, or if `src/analytics/` imports from `src.ibkr`.

**If you need to reference a forbidden symbol in a docstring, test, or the guard itself,
add `# readonly-guard: allow` to that line.**

---

## Project summary

A local Streamlit dashboard that:
1. Reads live portfolio positions from IBKR (via TWS or IB Gateway API).
2. Accepts a candidate ticker to evaluate.
3. Fetches historical daily bars for all holdings, the candidate, and a benchmark (SPY).
4. Computes portfolio-fit metrics: correlation, beta, alpha, Sharpe, Sortino, downside
   beta, MCTR, drawdown overlap, sector overlap.
5. Runs a what-if simulation: how would portfolio risk/return change if I added $X of
   this asset?

---

## Where things live

```
config/
  settings.py         Frozen Settings dataclass, get_settings() singleton
  instruments.yaml    Fallback sector/asset-class map for ETFs and bond funds
src/
  ibkr/
    _backend.py       ← SINGLE import point for ib_async; all other code goes here
    connection.py     IBRuntime (dedicated asyncio thread), IBKRAdapter Protocol,
                      ReadOnlyIB proxy, typed error handling
    pacing.py         PacingGovernor (IBKR historical data rate limiter)
    portfolio.py      fetch positions, weights, FX conversion, PortfolioSnapshot
    market_data.py    plan_requests(), fetch_bars() dispatching to sources
    mock.py           MockIBAdapter — full app runs with no TWS connection
  data/
    cache.py          BarCache — parquet per-symbol, atomic writes, staleness check
    sources/
      ibkr_source.py  Paced, cache-integrated IBKR fetch
      yf_source.py    yfinance bulk fetch (free, no pacing)
  analytics/
    returns.py        Returns matrix, alignment, portfolio series (pure math)
    risk_metrics.py   vol, Sharpe, Sortino, drawdown, VaR/CVaR, MCTR
    fit_metrics.py    correlation, beta, alpha (two variants), downside beta, overlap
    simulator.py      What-if proposed weights, simulate(), sweep()
  dashboard/
    app.py            Streamlit entry point
    charts.py         Pure (data) -> go.Figure functions
    components.py     Metric cards, interpret() one-liners, UI helpers
tests/
  conftest.py         FakeBackend, deterministic RNG fixtures, no-socket guard
  test_settings.py    Settings validators
  test_returns.py     Returns matrix, alignment, portfolio series
  test_risk_metrics.py Sharpe, Sortino, drawdown, VaR, MCTR — closed-form assertions
  test_fit_metrics.py  Beta, alpha, downside beta, overlap — exact OLS fixture
  test_simulator.py   What-if invariants
  test_cache.py       Cache upsert, staleness, atomic write
  test_pacing.py      PacingGovernor with virtual clock
  test_ibkr_mocks.py  FakeBackend exercises real IBRuntime/pacing code paths
  test_readonly_guard.py Architecture rule tests (this file runs in CI)
  test_end_to_end.py  Golden report on synthetic data (MockIBAdapter)
.claude/
  settings.json       Tool permission rules (deny order-placement, restrict writes)
  hooks/no_orders.py  Read-only content guard (PreToolUse + Stop + pre-commit)
  skills/
    quant-metrics/SKILL.md    Every formula, input shape, convention, edge case
    ibkr-integration/SKILL.md IBKR pacing rules, error codes, port table, ib_async
  agents/
    quant-reviewer.md     Reviews src/analytics/ for formula correctness
    ibkr-mock-tester.md   Runs mocked IBKR tests; never opens a live connection
  commands/
    add-metric.md     /add-metric — scaffolds a new metric + test + SKILL.md entry
    check-readonly.md /check-readonly — manual read-only scan
scripts/
  install_hooks.sh    Installs pre-commit hook into .git/hooks/
```

---

## Commands

```bash
# Create virtualenv (use Python 3.13 — the scientific stack wheels are most
# stable here; 3.14 works but may be missing a wheel on first try)
py -3.13 -m venv .venv
source .venv/Scripts/activate           # Git Bash on Windows

# Install all dependencies
pip install -r requirements.txt -r requirements-dev.txt

# Install the pre-commit read-only guard
bash scripts/install_hooks.sh

# Run tests (no IBKR connection needed — all mocked by default)
python -m pytest -q

# Lint and format
ruff check . && ruff format --check .

# Type-check (strict for src/analytics/, lenient for src/ibkr/)
mypy src config

# Run the dashboard in MOCK mode (no TWS needed — uses synthetic data)
BACKEND=mock streamlit run src/dashboard/app.py --server.address 127.0.0.1

# Run the read-only guard scan manually
python .claude/hooks/no_orders.py --scan

# Invoke a skill
/quant-metrics   ← load formulas before touching src/analytics/
/ibkr-integration ← load IBKR notes before touching src/ibkr/
```

---

## IBKR ports and connections

| Mode | TWS | IB Gateway |
|---|---|---|
| **Paper trading** | **7497** | **4002** |
| **Live trading** | 7496 | 4001 |

To enable the API in TWS:
1. Edit → Global Configuration → API → Settings
2. ✅ Enable ActiveX and Socket Clients
3. Socket port: 7497 (paper)
4. Trusted IPs: `127.0.0.1`
5. ✅ **Read-Only API** ← mandatory
6. Set a unique clientId (default 17)

**Unit tests must never require a live IBKR connection.**  All IBKR-touching tests use
`FakeBackend` (in `tests/conftest.py`) or `MockIBAdapter` (in `src/ibkr/mock.py`).
Live tests are marked `@pytest.mark.live` and deselected by default.

---

## Skills to consult

| Skill | When to use |
|---|---|
| `/quant-metrics` or `Read .claude/skills/quant-metrics/SKILL.md` | Before implementing or reviewing any function in `src/analytics/` |
| `/ibkr-integration` or `Read .claude/skills/ibkr-integration/SKILL.md` | Before implementing or reviewing any file in `src/ibkr/` |

---

## Key conventions (pinned by tests — changing them invalidates saved comparisons)

- **252 trading days** per year
- `daily_rf = (1 + rf_annual)**(1/252) - 1` (geometric, not `rf/252`)
- Alpha annualised **arithmetically** (`× 252`)
- Geometric annualised return; `sqrt`-scaling for vol
- `ddof=1` everywhere
- **Simple** (not log) returns canonical; `r_p = Σ wᵢrᵢ` requires this
- Sortino: **full-n denominator** (Sortino's original)
- VaR/CVaR: **historical empirical**, `np.quantile` linear interpolation, reported as
  **positive** loss
- Downside beta: demeaned on the **subset** (not full-sample means)
- `ADJUSTED_LAST` (total return) preferred; `TRADES` fallback recorded in cache meta

---

## MCP server recommendations (for setup — nothing is configured here)

- **GitHub MCP server** (`github.com/github/github-mcp-server`): create the repo, push
  commits, open PRs without leaving the session.
- **Context7 / docs-lookup MCP**: check current `ib_async`, `pandas`, `statsmodels` API
  signatures while coding — hallucinated method signatures are a common failure mode.
- **IBKR MCP (community, optional)**: several community servers expose `get_positions`
  etc.  If you use one: point it at a **paper account**, enable only read-only tools,
  and treat the server code as untrusted until reviewed.  The app itself talks to IBKR
  directly via `ib_async`, not through this MCP layer.

To configure: add a `.mcp.json` at the repo root (it is gitignored by default — add an
exception if you want to share the config).

---

## pandas version pin

`pandas >= 2.2, < 3` is pinned in `requirements.txt`.  `statsmodels` 0.15 declares
`pandas >= 1.4, != 2.1.0` with no explicit upper bound and has not been tested on pandas 3.x.
Do not upgrade pandas to 3.x until statsmodels confirms compatibility.

---

*This tool is a personal portfolio analysis aid.  It is NOT financial advice and depends
on the accuracy and availability of IBKR market data subscriptions.*
