"""
Streamlit dashboard entry point.

Run:
    BACKEND=mock streamlit run src/dashboard/app.py --server.address 127.0.0.1

The ``sys.path`` fix below ensures project imports work whether launched via
``streamlit run src/dashboard/app.py`` (which puts src/dashboard/ on sys.path)
or via ``python -m streamlit run`` from the repo root.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is on sys.path regardless of how streamlit was invoked
_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import os
from datetime import timedelta

import pandas as pd
import streamlit as st

from config.settings import get_settings
from src.dashboard.charts import (
    contribution_to_corr_chart,
    correlation_heatmap,
    cumulative_returns_chart,
    internal_correlation_chart,
    mctr_chart,
    quarterly_comparison_bars,
    rolling_correlation_chart,
    sweep_chart,
    technicals_chart,
    underwater_chart,
    weights_treemap,
)
from src.dashboard.components import (
    connection_badge,
    connection_pill_text,
    fmt_dollars,
    fmt_metric,
    fmt_pct,
    fmt_ratio,
    interpret,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Dashbordz — Portfolio Fit",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Settings ──────────────────────────────────────────────────────────────────

settings = get_settings()

# ── Session state defaults ────────────────────────────────────────────────────

if "adapter" not in st.session_state:
    st.session_state.adapter = None
if "connection_info" not in st.session_state:
    st.session_state.connection_info = None
if "bars_dict" not in st.session_state:
    st.session_state.bars_dict = {}
if "fetch_report" not in st.session_state:
    st.session_state.fetch_report = None
if "snapshot" not in st.session_state:
    st.session_state.snapshot = None


# ── Adapter construction (cached across reruns) ────────────────────────────────


@st.cache_resource
def _build_adapter(backend: str):
    from src.ibkr._backend import load_backend
    cls = load_backend(backend)
    if backend == "mock":
        return cls()
    return cls(
        host=settings.ib_host,
        port=settings.ib_port,
        client_id=settings.ib_client_id,
        readonly_ack=settings.ib_readonly_ack,
        connect_timeout=settings.connect_timeout_s,
        request_timeout=settings.request_timeout_s,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────


def _sidebar():
    with st.sidebar:
        st.title("Dashbordz")
        st.caption("Portfolio fit analysis — read-only")
        st.divider()

        # Connection panel
        backend = os.environ.get("BACKEND", settings.backend.value if hasattr(settings.backend, "value") else str(settings.backend)).lower()
        info = st.session_state.connection_info
        badge = connection_badge(info)
        st.markdown(f"**{badge}**")
        if info:
            st.caption(connection_pill_text(info))

        if backend != "mock":
            ack = st.checkbox(
                "I have enabled Read-Only API in TWS",
                value=settings.ib_readonly_ack,
                key="readonly_ack_cb",
            )
        else:
            ack = True

        col_connect, col_disc = st.columns(2)
        with col_connect:
            if st.button("Connect", disabled=(not ack and backend != "mock")):
                try:
                    adapter = _build_adapter(backend)
                    conn = adapter.connect()
                    st.session_state.adapter = adapter
                    st.session_state.connection_info = conn
                    st.rerun()
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")
        with col_disc:
            if st.button("Disconnect"):
                if st.session_state.adapter:
                    st.session_state.adapter.disconnect()
                st.session_state.adapter = None
                st.session_state.connection_info = None
                st.session_state.snapshot = None
                st.session_state.bars_dict = {}
                st.rerun()

        st.divider()

        # Candidate ticker
        candidate = st.text_input(
            "Candidate ticker",
            value="NVDA",
            placeholder="e.g. NVDA, TLT, GLD",
        ).strip().upper()

        # Benchmark
        benchmark = st.text_input("Benchmark", value=settings.benchmark).strip().upper()

        # Lookback — slider sets a default; date input is the final authority
        lookback = st.slider(
            "Lookback (years)",
            min_value=1.0,
            max_value=10.0,
            value=float(settings.lookback_years),
            step=0.5,
        )
        _slider_start = (pd.Timestamp.now().normalize() - timedelta(days=int(lookback * 365))).date()
        start_date = st.date_input(
            "Start date",
            value=_slider_start,
            max_value=pd.Timestamp.now().date(),
            help="Set the exact start date for bar data. Overrides the slider above.",
        )

        # Risk-free rate
        rf = st.number_input(
            "Risk-free rate (annual)",
            min_value=0.0,
            max_value=0.25,
            value=float(settings.risk_free_rate),
            step=0.005,
            format="%.3f",
        )

        # Price source
        price_source = st.radio(
            "Price source",
            options=["ibkr", "yfinance"],
            index=0,
            horizontal=True,
        )

        # Funding mode
        funding = st.radio(
            "Funding mode",
            options=["pro_rata", "idle_cash", "new_cash"],
            format_func=lambda x: x.replace("_", " ").title(),
        )

        # Amount input
        amount = st.number_input(
            "Amount to invest ($)",
            min_value=0.0,
            value=10_000.0,
            step=1_000.0,
        )

        st.divider()

        # Fetch buttons
        need_end = pd.Timestamp.now().normalize()
        need_start = pd.Timestamp(start_date)

        col_fetch, col_quick = st.columns(2)
        with col_fetch:
            fetch_clicked = st.button(
                "Fetch data",
                disabled=st.session_state.adapter is None,
            )
        with col_quick:
            quick_clicked = st.button(
                "Quick start (1y)",
                disabled=st.session_state.adapter is None,
            )

        if fetch_clicked or quick_clicked:
            _do_fetch(
                need_start=need_start if fetch_clicked else need_end - timedelta(days=365),
                need_end=need_end,
                candidate=candidate,
                benchmark=benchmark,
                price_source=price_source,
            )

        st.divider()
        st.caption(
            "This tool is a personal portfolio analysis aid. "
            "NOT financial advice."
        )

    return dict(
        candidate=candidate,
        benchmark=benchmark,
        lookback=lookback,
        rf=rf,
        price_source=price_source,
        funding=funding,
        amount=amount,
        need_start=need_start,
        need_end=need_end,
    )


def _do_fetch(*, need_start, need_end, candidate, benchmark, price_source):
    """Load positions and fetch bars, updating session state."""
    adapter = st.session_state.adapter
    if adapter is None:
        st.error("Not connected.")
        return

    with st.spinner("Loading positions…"):
        try:
            from src.ibkr.portfolio import snapshot as build_snapshot
            snap = build_snapshot(adapter)
            st.session_state.snapshot = snap
            for w in snap.warnings:
                st.warning(w)
        except Exception as exc:
            st.error(f"Failed to load positions: {exc}")
            return

    snap = st.session_state.snapshot
    from src.ibkr.portfolio import yfinance_symbol
    internal_symbols = list(snap.weights.index) + [candidate, benchmark]
    internal_symbols = list(dict.fromkeys(internal_symbols))

    # Translate each internal symbol to a real yfinance/IBKR ticker.
    # Build a reverse map so results can be stored under the internal name.
    fetch_to_internal: dict[str, str] = {}
    for sym in internal_symbols:
        yf_sym = yfinance_symbol(sym)
        # If two internals map to the same yfinance symbol, keep the first mapping
        # (e.g. MRK_EUR and MRK both mapping to MRK — shouldn't happen in practice)
        if yf_sym not in fetch_to_internal:
            fetch_to_internal[yf_sym] = sym
    symbols = list(fetch_to_internal.keys())

    from src.data.cache import BarCache
    cache = BarCache(settings.cache_dir)

    progress_bar = st.progress(0, text="Fetching bars…")
    total = len(symbols)

    def on_progress(sym, status_str):
        idx = symbols.index(sym) if sym in symbols else 0
        progress_bar.progress(idx / total, text=f"{sym}: {status_str}")

    with st.spinner("Fetching historical bars…"):
        try:
            from src.ibkr.market_data import fetch_bars
            bars_raw, report = fetch_bars(
                symbols,
                adapter=adapter,
                cache=cache,
                need_start=need_start,
                need_end=need_end,
                price_source=price_source,
                ttl_minutes=settings.cache_ttl_minutes,
                progress_callback=on_progress,
            )
            # Remap keys back to internal symbol names so the rest of the app
            # can look up "MRK_EUR" and find bars originally fetched as "MRK.DE"
            bars_dict = {fetch_to_internal.get(k, k): v for k, v in bars_raw.items()}
            st.session_state.bars_dict = bars_dict
            st.session_state.fetch_report = report
        except Exception as exc:
            st.error(f"Fetch failed: {exc}")
            return

    progress_bar.empty()
    st.success(f"Loaded {len(bars_dict)} symbols.")
    st.rerun()


# ── Main layout ───────────────────────────────────────────────────────────────


def main():
    params = _sidebar()

    if st.session_state.adapter is None:
        _show_not_connected()
        return

    if not st.session_state.bars_dict:
        st.info("Use the **Fetch data** button in the sidebar to load portfolio data.")
        return

    tabs = st.tabs(["Overview", "Fit", "What-if", "Comparative", "Technicals", "Diagnostics"])

    with tabs[0]:
        _tab_overview(params)
    with tabs[1]:
        _tab_fit(params)
    with tabs[2]:
        _tab_whatif(params)
    with tabs[3]:
        _tab_comparative(params)
    with tabs[4]:
        _tab_technicals(params)
    with tabs[5]:
        _tab_diagnostics(params)


# ── Tab: Overview ─────────────────────────────────────────────────────────────


def _tab_overview(params):
    snap = st.session_state.snapshot
    bars = st.session_state.bars_dict

    if snap is None:
        st.info("No snapshot available.  Click 'Fetch data' in the sidebar.")
        return

    st.subheader("Positions")
    st.dataframe(
        snap.positions[["sec_type", "position", "market_value_base", "unrealized_pnl"]].style.format({
            "market_value_base": "${:,.0f}",
            "unrealized_pnl": "${:,.0f}",
        }),
        use_container_width=True,
    )

    if not snap.excluded.empty:
        with st.expander(f"Excluded positions ({len(snap.excluded)})"):
            st.dataframe(snap.excluded, use_container_width=True)
            dropped_pct = snap.excluded["weight"].abs().sum() * 100
            st.caption(f"Excluded positions account for {dropped_pct:.1f}% of NAV.")

    st.subheader("Weights")
    st.plotly_chart(weights_treemap(snap.weights), use_container_width=True)

    # ── Build position-based portfolio returns ────────────────────────────────
    # Use actual share counts (not percentage weights) so we don't imply daily
    # rebalancing back to today's allocation.
    holdings = [s for s in snap.positions.index if s in bars]
    if len(holdings) < 2:
        st.warning("Not enough holdings with price data to compute portfolio returns.")
        return

    price_frames: dict[str, pd.Series] = {}
    for s in holdings:
        close_col = bars[s].get("close") if hasattr(bars[s], "get") else bars[s]["close"]
        if close_col is not None and len(close_col) > 1:
            price_frames[s] = close_col

    if len(price_frames) < 2:
        st.warning("Not enough close price data to compute portfolio returns.")
        return

    prices_df = pd.DataFrame(price_frames).ffill().dropna()
    shares = snap.positions["position"].reindex(prices_df.columns).fillna(0.0)
    port_value = prices_df.dot(shares)
    port_returns = port_value.pct_change().dropna()

    # Candidate standalone returns (no portfolio weighting)
    candidate_sym = params["candidate"]
    cand_returns: pd.Series | None = None
    if candidate_sym in bars:
        _cand_close = bars[candidate_sym].get("close") if hasattr(bars[candidate_sym], "get") else bars[candidate_sym]["close"]
        if _cand_close is not None and len(_cand_close) > 1:
            _cr = _cand_close.pct_change().dropna()
            cand_returns = _cr[_cr.index >= port_returns.index[0]]

    bench_sym = params["benchmark"]
    bench_ret: pd.Series | None = None
    _bench_df = bars.get(bench_sym)
    if _bench_df is not None and "close" in _bench_df.columns and len(_bench_df) > 1:
        _br = _bench_df["close"].pct_change().dropna()
        bench_ret = _br[_br.index >= port_returns.index[0]]

    # Also build an aligned returns matrix for the risk-metrics block below
    from src.analytics.returns import build_returns_matrix, portfolio_return_series, align_returns
    from config.settings import RebalanceMode
    bar_frames = {s: bars[s] for s in holdings}
    _returns_matrix = build_returns_matrix(bar_frames)
    aligned, _align_report = align_returns(_returns_matrix, protect=())
    weights_aligned = snap.weights.reindex(aligned.columns).fillna(0.0)
    _wsum = weights_aligned.sum()
    if _wsum > 0:
        weights_aligned = weights_aligned / _wsum

    # ── IBKR actual P&L (straight from the broker, no modelling) ────────────────
    st.subheader("IBKR Reported P&L (open positions)")
    _total_unreal = float(snap.positions["unrealized_pnl"].fillna(0).sum())
    _total_real   = float(snap.positions["realized_pnl"].fillna(0).sum())
    _market_base  = float(snap.positions["market_value_base"].sum())
    _cost_base    = _market_base - _total_unreal
    _unreal_pct   = _total_unreal / _cost_base if _cost_base > 0 else 0.0
    _c1, _c2, _c3 = st.columns(3)
    _c1.metric("Unrealized P&L",        fmt_dollars(_total_unreal))
    _c2.metric("Unrealized Return",      fmt_pct(_unreal_pct))
    _c3.metric("Realized P&L (closed)", fmt_dollars(_total_real))
    st.caption(
        "P&L values are as reported by IBKR in the account base currency. "
        "The chart below is NOT this number — see the note under the chart."
    )
    st.divider()

    # ── Position-based cumulative return ──────────────────────────────────────
    st.subheader("Cumulative Return")
    st.caption(
        "Reconstructed from today's share counts priced at each historical date "
        "(buy-and-hold of current positions). This still differs from your actual "
        "realised return because trades made during the period are not reflected. "
        "Use the IBKR P&L tiles above for your actual performance. "
        f"The candidate **{candidate_sym}** is shown as its standalone cumulative "
        "return — no portfolio weight is assumed."
    )
    st.plotly_chart(
        cumulative_returns_chart(
            port_returns,
            candidate=cand_returns,
            benchmark=bench_ret,
            candidate_label=candidate_sym,
        ),
        use_container_width=True,
    )

    st.subheader("Drawdown")
    st.plotly_chart(underwater_chart(port_returns), use_container_width=True)

    # Quick stats
    from src.analytics.risk_metrics import sharpe, max_drawdown, portfolio_vol, cov_matrix
    from src.analytics.returns import ann_return, ann_vol

    cov = cov_matrix(aligned, trading_days=252)
    pv = portfolio_vol(weights_aligned, cov)
    sr = sharpe(port_returns, rf_annual=params["rf"])
    ar = ann_return(port_returns)
    av = ann_vol(port_returns)
    dd = max_drawdown(port_returns).max_drawdown

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ann. Return", fmt_pct(ar))
    col2.metric("Ann. Vol",    fmt_pct(av))
    col3.metric("Sharpe",      fmt_ratio(sr))
    col4.metric("Max Drawdown", fmt_pct(dd))


# ── Tab: Fit ──────────────────────────────────────────────────────────────────


def _tab_fit(params):
    snap = st.session_state.snapshot
    bars = st.session_state.bars_dict
    candidate = params["candidate"]
    rf = params["rf"]

    if snap is None or not bars:
        st.info("Load data first.")
        return

    if candidate not in bars:
        st.warning(f"No data for candidate {candidate}. Add it via 'Fetch data'.")
        return

    from src.analytics.returns import build_returns_matrix, portfolio_return_series, align_returns
    from src.analytics.fit_metrics import (
        correlation,
        portfolio_relative_alpha,
        jensens_alpha,
        downside_beta,
        drawdown_overlap,
        candidate_vs_holdings,
        correlation_matrix,
    )
    from src.analytics.risk_metrics import rolling_corr
    from config.settings import RebalanceMode

    holdings = [s for s in snap.weights.index if s in bars]
    missing_bars = [s for s in snap.weights.index if s not in bars]
    if missing_bars:
        st.warning(f"No price data fetched for: {', '.join(missing_bars)} — excluded from analytics. "
                   "Check Diagnostics → Fetch Report for details.")
    bar_frames = {s: bars[s] for s in holdings + [candidate]}
    returns_raw = build_returns_matrix(bar_frames)
    aligned, align_report_fit = align_returns(returns_raw, protect=(candidate,), min_coverage=0.3)
    if align_report_fit.dropped:
        st.warning(f"Dropped from Fit analysis (insufficient history): {', '.join(align_report_fit.dropped)}")

    if candidate not in aligned.columns:
        st.warning(f"Candidate {candidate} was dropped during alignment (insufficient history).")
        return

    weights_aligned = snap.weights.reindex([c for c in aligned.columns if c != candidate]).fillna(0.0)
    wsum = weights_aligned.sum()
    if wsum > 0:
        weights_aligned = weights_aligned / wsum

    port_ret = portfolio_return_series(aligned.drop(columns=[candidate]), weights_aligned, mode=RebalanceMode.FIXED)
    cand_ret = aligned[candidate]

    # Core metrics
    corr_result = correlation(cand_ret, port_ret)
    alpha_result = portfolio_relative_alpha(cand_ret, port_ret, rf_annual=rf)
    jensen = jensens_alpha(cand_ret, aligned.get(params["benchmark"], port_ret), rf_annual=rf)
    db_result = downside_beta(cand_ret, port_ret)
    dd_overlap = drawdown_overlap(cand_ret, port_ret)

    # Headline tiles
    st.subheader(f"Fit: {candidate} vs Portfolio")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correlation", fmt_ratio(corr_result.pearson))
    c2.metric("Portfolio Alpha (ann)", fmt_pct(alpha_result.alpha_annual))
    c3.metric("Appraisal Ratio", fmt_ratio(alpha_result.appraisal_ratio))
    c4.metric("Max Attainable Sharpe", fmt_ratio(
        (alpha_result.appraisal_ratio**2 + 0.5**2)**0.5
    ) if not (alpha_result.appraisal_ratio != alpha_result.appraisal_ratio) else "—")

    st.caption(f"Alpha t-stat: {fmt_ratio(alpha_result.t_alpha)} | n={alpha_result.n_obs} obs")

    with st.expander("Jensen's Alpha vs Benchmark (context only)"):
        st.metric("Jensen's Alpha", fmt_pct(jensen.alpha_annual))
        st.caption(f"t={fmt_ratio(jensen.t_alpha)} | β={fmt_ratio(jensen.beta)}")

    st.divider()

    # Correlation heatmap — extended with a Portfolio column/row
    st.subheader("Correlation Matrix")
    corr_mat = correlation_matrix(aligned)

    # Add a "Portfolio" column/row: corr(each_asset, current_portfolio)
    port_corr_each = aligned.corrwith(port_ret)
    corr_mat_ext = corr_mat.copy()
    corr_mat_ext["Portfolio"] = port_corr_each
    port_row = port_corr_each.copy()
    port_row["Portfolio"] = 1.0
    corr_mat_ext.loc["Portfolio"] = port_row

    st.plotly_chart(correlation_heatmap(corr_mat_ext), use_container_width=True)

    # Internal correlation: mean |ρ| of each asset against all other assets
    n_assets = len(corr_mat)
    if n_assets > 1:
        internal_corr = (
            (corr_mat.abs().sum(axis=1) - 1.0) / (n_assets - 1)
        ).sort_values(ascending=False)
        internal_corr.name = "internal_corr"
        st.subheader("Internal Correlation")
        st.caption(
            "Mean absolute pairwise correlation of each asset with all other portfolio assets. "
            "Higher = more correlated with the rest (potentially redundant). "
            "Lower = more diversifying."
        )
        st.plotly_chart(internal_correlation_chart(internal_corr), use_container_width=True)

    # Contribution to correlation
    st.subheader("Contribution to Correlation")
    cvc_df = candidate_vs_holdings(cand_ret, aligned.drop(columns=[candidate]), weights_aligned)
    st.plotly_chart(contribution_to_corr_chart(cvc_df), use_container_width=True)
    st.dataframe(cvc_df.style.format({
        "weight":  "{:.1%}",
        "corr":    "{:.3f}",
        "contribution_to_corr": "{:.4f}",
    }), use_container_width=True)

    # Rolling correlation
    st.subheader("Rolling 63-day Correlation")
    rc = rolling_corr(cand_ret, port_ret, window=63)
    st.plotly_chart(rolling_correlation_chart(rc), use_container_width=True)

    # Downside beta
    st.subheader("Downside Beta")
    c1, c2, c3 = st.columns(3)
    c1.metric("Beta Down", fmt_ratio(db_result.beta_down))
    c2.metric("Beta Up",   fmt_ratio(db_result.beta_up))
    c3.metric("Asymmetry", fmt_ratio(db_result.asymmetry))
    st.caption(
        f"Co-negative rate: {fmt_pct(db_result.co_negative_rate)} | "
        f"n={db_result.n_days} tail days | {interpret('asymmetry', db_result.asymmetry)}"
    )

    # Drawdown overlap
    st.subheader("Drawdown Overlap")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jaccard", fmt_ratio(dd_overlap.jaccard))
    c2.metric("P(cand down | port down)", fmt_pct(dd_overlap.conditional_rate))
    c3.metric("Corr in Drawdown", fmt_ratio(dd_overlap.corr_in_drawdown))
    if dd_overlap.episodes is not None and not dd_overlap.episodes.empty:
        with st.expander("Episode table"):
            st.dataframe(dd_overlap.episodes, use_container_width=True)


# ── Tab: What-if ──────────────────────────────────────────────────────────────


def _tab_whatif(params):
    snap = st.session_state.snapshot
    bars = st.session_state.bars_dict
    candidate = params["candidate"]
    rf = params["rf"]
    funding = params["funding"]
    amount = params["amount"]

    if snap is None or not bars or candidate not in bars:
        st.info("Load data and ensure the candidate is available.")
        return

    from src.analytics.returns import build_returns_matrix, align_returns
    from src.analytics.simulator import proposed_weights, simulate, sweep
    from src.analytics.risk_metrics import cov_matrix, portfolio_vol, mctr
    from config.settings import Funding

    holdings = [s for s in snap.weights.index if s in bars]
    bar_frames = {s: bars[s] for s in holdings + [candidate]}
    returns_raw = build_returns_matrix(bar_frames)
    aligned, align_report_wi = align_returns(returns_raw, protect=(candidate,), min_coverage=0.3)
    if align_report_wi.dropped:
        st.warning(f"Dropped from What-if analysis (insufficient history): {', '.join(align_report_wi.dropped)}")

    if candidate not in aligned.columns:
        st.warning("Candidate was dropped during alignment.")
        return

    weights_aligned = snap.weights.reindex([c for c in aligned.columns if c != candidate]).fillna(0.0)
    wsum = weights_aligned.sum()
    if wsum > 0:
        weights_aligned = weights_aligned / wsum

    funding_mode = Funding[funding.upper()]
    alloc = proposed_weights(
        weights_aligned,
        candidate,
        portfolio_value=snap.net_liquidation,
        amount=amount,
        funding=funding_mode,
    )

    sim_result = simulate(
        aligned,
        alloc,
        rf_annual=rf,
    )

    st.subheader(f"What-if: Add {candidate}")
    st.caption(
        f"Funding: **{funding}** | Amount: **{fmt_dollars(amount)}** | "
        f"Proposed weight: **{fmt_pct(alloc.weights_after.get(candidate, 0.0))}**"
    )

    # Before/after delta table
    st.subheader("Metrics Before / After")
    df_sim = sim_result.to_frame()
    st.dataframe(df_sim.style.format({
        "before": "{:.4f}",
        "after":  "{:.4f}",
        "delta":  "{:+.4f}",
    }), use_container_width=True)

    # Trades display-only
    with st.expander("Weight changes (display only — THIS PLACES NO ORDERS)"):
        trades = alloc.trades
        st.dataframe(trades.style.format({
            "delta_weight": "{:+.1%}",
            "delta_value":  "${:+,.0f}",
        }), use_container_width=True)
        st.caption("⚠️ THIS PLACES NO ORDERS — display only.")

    # MCTR before/after
    st.subheader("Marginal Contribution to Risk (MCTR)")
    st.plotly_chart(
        mctr_chart(sim_result.mctr_before, sim_result.mctr_after),
        use_container_width=True,
    )

    # Weight sweep
    st.subheader("Risk/Return by Candidate Weight")
    st.caption("The highlighted range shows weights where Sharpe ≥ current portfolio Sharpe.")

    import numpy as np
    sweep_df = sweep(
        aligned,
        weights_aligned,
        candidate,
        rf_annual=rf,
        funding=funding_mode,
        portfolio_value=snap.net_liquidation,
        grid=np.arange(0, 0.51, 0.02),
    )
    st.plotly_chart(sweep_chart(sweep_df), use_container_width=True)

    best_w = sweep_df.loc[sweep_df["sharpe"].idxmax()].name if not sweep_df.empty else None
    if best_w is not None:
        st.caption(
            f"In-sample Sharpe-maximising weight: {best_w:.0%} — "
            "**overfit; not advice** (SE ≈ 0.58 on 756 days)."
        )


# ── Tab: Comparative ──────────────────────────────────────────────────────────


def _tab_comparative(params):
    import math

    snap = st.session_state.snapshot
    bars = st.session_state.bars_dict
    candidate = params["candidate"]
    rf = params["rf"]
    bench_sym = params["benchmark"]

    if snap is None or not bars or candidate not in bars:
        st.info("Load data first.")
        return

    from src.analytics.returns import (
        build_returns_matrix, portfolio_return_series, align_returns, ann_vol,
    )
    from src.analytics.fit_metrics import ols_regression, jensens_alpha
    from src.analytics.risk_metrics import sharpe, sortino, cvar_historical, max_drawdown
    from config.settings import RebalanceMode

    holdings = [s for s in snap.weights.index if s in bars]
    include = list(dict.fromkeys(holdings + [candidate] + ([bench_sym] if bench_sym in bars else [])))
    raw = build_returns_matrix({s: bars[s] for s in include})
    aligned, _ = align_returns(raw, protect=(candidate,), min_coverage=0.3)

    if candidate not in aligned.columns:
        st.warning(f"{candidate} was dropped during alignment (insufficient history).")
        return

    cand_ret = aligned[candidate]
    holdings_in = [s for s in holdings if s in aligned.columns]
    weights_al = snap.weights.reindex(holdings_in).fillna(0.0)
    wsum = weights_al.sum()
    if wsum > 0:
        weights_al /= wsum

    port_ret = portfolio_return_series(aligned[holdings_in], weights_al, mode=RebalanceMode.FIXED)
    bench_ret = aligned[bench_sym] if bench_sym in aligned.columns else None

    # ── Quarterly helpers ─────────────────────────────────────────────────────

    def _qtr_ols(y: pd.Series, x: pd.Series, min_days: int = 15):
        df2 = pd.concat([y, x], axis=1).dropna()
        alphas: dict[str, float] = {}
        betas: dict[str, float] = {}
        for q_end, grp in df2.groupby(pd.Grouper(freq="QE")):
            if len(grp) < min_days:
                continue
            lbl = f"{q_end.year}-Q{q_end.quarter}"
            try:
                res = ols_regression(grp.iloc[:, 0], grp.iloc[:, 1], rf_annual=rf)
                alphas[lbl] = res.alpha_annual if math.isfinite(res.alpha_annual) else float("nan")
                betas[lbl]  = res.beta         if math.isfinite(res.beta)         else float("nan")
            except Exception:
                alphas[lbl] = betas[lbl] = float("nan")
        return pd.Series(alphas), pd.Series(betas)

    def _qtr_scalar(r: pd.Series, fn, min_days: int = 15):
        result: dict[str, float] = {}
        for q_end, grp in r.dropna().groupby(pd.Grouper(freq="QE")):
            if len(grp) < min_days:
                continue
            lbl = f"{q_end.year}-Q{q_end.quarter}"
            try:
                val = float(fn(grp))
                result[lbl] = val if math.isfinite(val) else float("nan")
            except Exception:
                result[lbl] = float("nan")
        return pd.Series(result)

    sharpe_fn  = lambda r: sharpe(r, rf_annual=rf)
    sortino_fn = lambda r: sortino(r)
    cvar_fn    = lambda r: cvar_historical(r, level=0.95)
    maxdd_fn   = lambda r: max_drawdown(r).max_drawdown
    vol_fn     = lambda r: ann_vol(r)

    # ── Section A: Quarter-by-quarter metrics ─────────────────────────────────
    st.subheader(f"Quarter-by-Quarter: {candidate} vs Portfolio")

    al_port, bt_port = _qtr_ols(cand_ret, port_ret)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(quarterly_comparison_bars(
            al_port, candidate_label=f"{candidate} α",
            title="Quarterly Alpha vs Portfolio", y_title="Alpha (ann. %)", pct=True,
        ), use_container_width=True)
    with col2:
        st.plotly_chart(quarterly_comparison_bars(
            bt_port, candidate_label=f"{candidate} β",
            title="Quarterly Beta vs Portfolio", y_title="Beta",
        ), use_container_width=True)

    if bench_ret is not None:
        st.subheader(f"Quarter-by-Quarter: {candidate} vs {bench_sym}")
        al_bench, bt_bench = _qtr_ols(cand_ret, bench_ret)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(quarterly_comparison_bars(
                al_bench, candidate_label=f"{candidate} α",
                title=f"Quarterly Alpha vs {bench_sym}", y_title="Alpha (ann. %)", pct=True,
            ), use_container_width=True)
        with col2:
            st.plotly_chart(quarterly_comparison_bars(
                bt_bench, candidate_label=f"{candidate} β",
                title=f"Quarterly Beta vs {bench_sym}", y_title="Beta",
            ), use_container_width=True)

    st.subheader("Sharpe / Sortino / Risk (Quarterly)")

    sharpe_c  = _qtr_scalar(cand_ret, sharpe_fn)
    sharpe_p  = _qtr_scalar(port_ret,  sharpe_fn)
    sortino_c = _qtr_scalar(cand_ret, sortino_fn)
    sortino_p = _qtr_scalar(port_ret,  sortino_fn)
    cvar_c    = _qtr_scalar(cand_ret, cvar_fn)
    cvar_p    = _qtr_scalar(port_ret,  cvar_fn)
    maxdd_c   = _qtr_scalar(cand_ret, maxdd_fn)
    maxdd_p   = _qtr_scalar(port_ret,  maxdd_fn)
    vol_c     = _qtr_scalar(cand_ret, vol_fn)
    vol_p     = _qtr_scalar(port_ret,  vol_fn)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(quarterly_comparison_bars(
            sharpe_c, sharpe_p, candidate_label=candidate, reference_label="Portfolio",
            title="Quarterly Sharpe Ratio", y_title="Sharpe",
        ), use_container_width=True)
    with col2:
        st.plotly_chart(quarterly_comparison_bars(
            sortino_c, sortino_p, candidate_label=candidate, reference_label="Portfolio",
            title="Quarterly Sortino Ratio", y_title="Sortino",
        ), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(quarterly_comparison_bars(
            cvar_c, cvar_p, candidate_label=candidate, reference_label="Portfolio",
            title="Quarterly 95% CVaR (↓ better)", y_title="CVaR (%)", pct=True,
        ), use_container_width=True)
    with col2:
        st.plotly_chart(quarterly_comparison_bars(
            maxdd_c, maxdd_p, candidate_label=candidate, reference_label="Portfolio",
            title="Quarterly Max Drawdown (↑ better)", y_title="Max DD (%)", pct=True,
        ), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(quarterly_comparison_bars(
            vol_c, vol_p, candidate_label=candidate, reference_label="Portfolio",
            title="Quarterly Ann. Volatility", y_title="Vol (%)", pct=True,
        ), use_container_width=True)
    with col2:
        if bench_ret is not None:
            ir_vals: dict[str, float] = {}
            df_ir = pd.concat([cand_ret, bench_ret], axis=1).dropna()
            for q_end, grp in df_ir.groupby(pd.Grouper(freq="QE")):
                if len(grp) < 15:
                    continue
                lbl = f"{q_end.year}-Q{q_end.quarter}"
                try:
                    res = ols_regression(grp.iloc[:, 0], grp.iloc[:, 1], rf_annual=rf)
                    ir_vals[lbl] = res.appraisal_ratio if math.isfinite(res.appraisal_ratio) else float("nan")
                except Exception:
                    ir_vals[lbl] = float("nan")
            st.plotly_chart(quarterly_comparison_bars(
                pd.Series(ir_vals), candidate_label=candidate,
                title=f"Quarterly Appraisal Ratio vs {bench_sym}", y_title="Appraisal Ratio",
            ), use_container_width=True)

    # ── Section B: Holdings rankings ──────────────────────────────────────────
    st.divider()
    st.subheader("Holdings Rankings vs Benchmark")

    if bench_ret is None:
        st.info(f"Benchmark {bench_sym} not available — load it via Fetch data.")
    elif not holdings_in:
        st.info("No holdings with aligned data.")
    else:
        metrics_rows: dict[str, dict[str, float]] = {}
        for sym in holdings_in:
            h = aligned[sym]
            try:
                reg = jensens_alpha(h, bench_ret, rf_annual=rf)
                alph = reg.alpha_annual if math.isfinite(reg.alpha_annual) else float("nan")
            except Exception:
                alph = float("nan")
            sr = sharpe(h, rf_annual=rf)
            sot = sortino(h)
            cv = cvar_historical(h, level=0.95)
            metrics_rows[sym] = {
                "alpha":   alph,
                "sharpe":  sr  if math.isfinite(sr)  else float("nan"),
                "sortino": sot if math.isfinite(sot) else float("nan"),
                "cvar_95": cv  if math.isfinite(cv)  else float("nan"),
            }

        try:
            c_reg  = jensens_alpha(cand_ret, bench_ret, rf_annual=rf)
            c_alph = c_reg.alpha_annual if math.isfinite(c_reg.alpha_annual) else float("nan")
        except Exception:
            c_alph = float("nan")
        c_sr  = sharpe(cand_ret, rf_annual=rf)
        c_sot = sortino(cand_ret)
        c_cv  = cvar_historical(cand_ret, level=0.95)
        cand_m = {
            "alpha":   c_alph,
            "sharpe":  c_sr  if math.isfinite(c_sr)  else float("nan"),
            "sortino": c_sot if math.isfinite(c_sot) else float("nan"),
            "cvar_95": c_cv  if math.isfinite(c_cv)  else float("nan"),
        }

        hldf = pd.DataFrame(metrics_rows).T

        def _bullet_row(sym: str, val: float, cand_val: float,
                        hi_better: bool, fmt_fn) -> str:
            ok = math.isfinite(val) and math.isfinite(cand_val)
            worse = ok and ((val < cand_val) if hi_better else (val > cand_val))
            tag = "🔴" if worse else "🟢"
            return f"- {tag} **{sym}**: {fmt_fn(val)}"

        metric_cfgs = [
            ("alpha",   "Alpha vs Benchmark", True,  lambda v: f"{v*100:+.2f}%"),
            ("sharpe",  "Sharpe Ratio",        True,  lambda v: f"{v:.3f}"),
            ("sortino", "Sortino Ratio",        True,  lambda v: f"{v:.3f}"),
            ("cvar_95", "95% CVaR",             False, lambda v: f"{v*100:.2f}%"),
        ]

        for col_name, label, hi_better, fmt_fn in metric_cfgs:
            st.subheader(f"Rankings: {label}")
            col_s = (
                hldf[col_name]
                .replace([float("inf"), float("-inf")], float("nan"))
                .dropna()
                .sort_values(ascending=not hi_better)
            )
            if col_s.empty:
                st.info("Insufficient data.")
                continue
            top5 = col_s.head(5)
            bot5 = col_s.tail(5).iloc[::-1]
            cv   = cand_m[col_name]

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Top 5** ({'best' if hi_better else 'lowest risk'})")
                for sym, val in top5.items():
                    st.markdown(_bullet_row(sym, val, cv, hi_better, fmt_fn))
            with c2:
                st.markdown(f"**Bottom 5** ({'worst' if hi_better else 'highest risk'})")
                for sym, val in bot5.items():
                    st.markdown(_bullet_row(sym, val, cv, hi_better, fmt_fn))
            ref_str = fmt_fn(cv) if math.isfinite(cv) else "N/A"
            st.caption(f"Reference — {candidate}: {ref_str}  •  🔴 = worse than {candidate}")

    # ── Section C: Correlation clusters ───────────────────────────────────────
    st.divider()
    st.subheader(f"Correlation with {candidate}")
    st.caption(
        "**Full-period**: Pearson correlation over the entire sample.  "
        "**Downside**: correlation on days when both the holding and "
        f"{candidate} had negative returns."
    )

    if holdings_in:
        other = aligned[holdings_in]
        full_corr = other.corrwith(cand_ret).sort_values()

        def _co_neg(a: pd.Series, b: pd.Series) -> float:
            df2 = pd.concat([a, b], axis=1).dropna()
            df2.columns = ["a", "b"]
            sub = df2[(df2["a"] < 0) & (df2["b"] < 0)]
            return float(sub["a"].corr(sub["b"])) if len(sub) >= 5 else float("nan")

        down_corr = (
            pd.Series({s: _co_neg(cand_ret, aligned[s]) for s in holdings_in})
            .dropna()
            .sort_values()
        )

        n_fc = min(5, len(full_corr))
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Top {n_fc} most positive — full-period**")
            for sym, val in full_corr.tail(n_fc).sort_values(ascending=False).items():
                st.markdown(f"- **{sym}**: {val:.3f}")
        with col2:
            st.markdown(f"**Top {n_fc} most negative — full-period**")
            for sym, val in full_corr.head(n_fc).items():
                st.markdown(f"- **{sym}**: {val:.3f}")

        if not down_corr.empty:
            n_dc = min(5, len(down_corr))
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Top {n_dc} most positive — downside**")
                for sym, val in down_corr.tail(n_dc).sort_values(ascending=False).items():
                    st.markdown(f"- **{sym}**: {val:.3f}")
            with col2:
                st.markdown(f"**Top {n_dc} most negative — downside**")
                for sym, val in down_corr.head(n_dc).items():
                    st.markdown(f"- **{sym}**: {val:.3f}")


# ── Tab: Technicals ───────────────────────────────────────────────────────────


def _tab_technicals(params):
    bars = st.session_state.bars_dict
    candidate = params["candidate"]

    if not bars or candidate not in bars:
        st.info(f"No data for **{candidate}**. Load data first.")
        return

    prices = bars[candidate]["close"].dropna()

    if len(prices) < 5:
        st.warning("Insufficient price data for technical analysis.")
        return

    ema20  = prices.ewm(span=20,  adjust=False).mean()
    ema50  = prices.ewm(span=50,  adjust=False).mean()
    ema200 = prices.ewm(span=200, adjust=False).mean()
    sma20  = prices.rolling(20).mean()
    std20  = prices.rolling(20).std(ddof=1)

    st.subheader(f"Technical Analysis: {candidate}")

    if len(prices) < 200:
        st.warning(
            f"Only {len(prices)} trading days available — "
            "EMA 200 requires a warm-up period; leading values are approximate."
        )

    # Cross status banner
    diff_now = float(ema50.iloc[-1] - ema200.iloc[-1])
    if diff_now > 0:
        st.success(
            f"📈 **Golden Cross active** — "
            f"EMA 50 ({ema50.iloc[-1]:.2f}) is above EMA 200 ({ema200.iloc[-1]:.2f})"
        )
    else:
        st.error(
            f"📉 **Death Cross active** — "
            f"EMA 50 ({ema50.iloc[-1]:.2f}) is below EMA 200 ({ema200.iloc[-1]:.2f})"
        )

    # Key level tiles
    cur = float(prices.iloc[-1])
    bb_up_now = float((sma20 + 2 * std20).iloc[-1])
    bb_dn_now = float((sma20 - 2 * std20).iloc[-1])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price",  f"{cur:.2f}")
    c2.metric("EMA 20",  f"{ema20.iloc[-1]:.2f}",  delta=f"{cur - ema20.iloc[-1]:.2f}")
    c3.metric("EMA 50",  f"{ema50.iloc[-1]:.2f}",  delta=f"{cur - ema50.iloc[-1]:.2f}")
    c4.metric("EMA 200", f"{ema200.iloc[-1]:.2f}", delta=f"{cur - ema200.iloc[-1]:.2f}")

    c1b, c2b = st.columns(2)
    c1b.metric("BB Upper (2σ)", f"{bb_up_now:.2f}")
    c2b.metric("BB Lower (2σ)", f"{bb_dn_now:.2f}")

    st.plotly_chart(
        technicals_chart(
            prices,
            candidate_label=candidate,
            title=f"{candidate} — Price & Technical Indicators",
        ),
        use_container_width=True,
    )


# ── Tab: Diagnostics ──────────────────────────────────────────────────────────


def _tab_diagnostics(params):
    info = st.session_state.connection_info
    report = st.session_state.fetch_report

    st.subheader("Backend")
    if info:
        st.code(connection_pill_text(info))
    else:
        st.info("Not connected.")

    st.subheader("Fetch Report")
    if report is not None:
        st.dataframe(report.to_frame(), use_container_width=True)
    else:
        st.info("No fetch report yet.")

    st.subheader("Cache Stats")
    try:
        from src.data.cache import BarCache
        cache = BarCache(get_settings().cache_dir)
        stats_df = cache.stats()
        if stats_df.empty:
            st.info("Cache is empty.")
        else:
            st.dataframe(stats_df, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not read cache stats: {exc}")

    st.subheader("Returns Export")
    bars = st.session_state.bars_dict
    snap = st.session_state.snapshot
    if bars and snap is not None:
        from src.analytics.returns import build_returns_matrix, align_returns
        holdings = [s for s in snap.weights.index if s in bars]
        if holdings:
            rm = build_returns_matrix({s: bars[s] for s in holdings})
            al, _ = align_returns(rm, protect=())
            csv = al.to_csv()
            st.download_button(
                "Download returns (CSV)",
                data=csv,
                file_name="returns.csv",
                mime="text/csv",
            )


# ── Not-connected state ───────────────────────────────────────────────────────


def _show_not_connected():
    st.title("Welcome to Dashbordz")
    st.markdown(
        """
        **Not connected to IBKR.** Either connect to TWS/Gateway or run in demo mode.

        ### TWS / IB Gateway setup

        1. Edit → Global Configuration → API → Settings
        2. ✅ Enable ActiveX and Socket Clients
        3. Socket port: **7497** (paper TWS) | **4002** (paper Gateway)
        4. Trusted IPs: `127.0.0.1`
        5. ✅ **Read-Only API** ← mandatory

        | Mode | TWS | IB Gateway |
        |---|---|---|
        | Paper | 7497 | 4002 |
        | Live  | 7496 | 4001 |

        Ensure `IB_CLIENT_ID` is unique across all connected clients.
        """
    )
    col1, col2 = st.columns(2)
    with col1:
        st.info("Set `BACKEND=mock` to run with synthetic data — no TWS needed.")
    with col2:
        st.info("Tick the **Read-Only API** checkbox, then click **Connect** in the sidebar.")


# ── Entry point ───────────────────────────────────────────────────────────────


if __name__ == "__main__" or True:
    main()
