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
    rolling_correlation_chart,
    sweep_chart,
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

    tabs = st.tabs(["Overview", "Fit", "What-if", "Diagnostics"])

    with tabs[0]:
        _tab_overview(params)
    with tabs[1]:
        _tab_fit(params)
    with tabs[2]:
        _tab_whatif(params)
    with tabs[3]:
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

    # Build returns for portfolio
    from src.analytics.returns import build_returns_matrix, portfolio_return_series, align_returns
    from config.settings import RebalanceMode

    holdings = [s for s in snap.weights.index if s in bars]
    if len(holdings) < 2:
        st.warning("Not enough holdings with price data to compute portfolio returns.")
        return

    bar_frames = {s: bars[s] for s in holdings}
    returns = build_returns_matrix(bar_frames)
    aligned, align_report = align_returns(returns, protect=())
    weights_aligned = snap.weights.reindex(aligned.columns).fillna(0.0)
    wsum = weights_aligned.sum()
    if wsum > 0:
        weights_aligned = weights_aligned / wsum

    port_fixed = portfolio_return_series(aligned, weights_aligned, mode=RebalanceMode.FIXED)
    port_drift = portfolio_return_series(aligned, weights_aligned, mode=RebalanceMode.DRIFT)

    bench_sym = params["benchmark"]
    bench_series = bars.get(bench_sym, pd.DataFrame()).get("close")
    if bench_series is not None and len(bench_series) > 1:
        bench_ret = bench_series.pct_change().dropna()
        bench_ret = bench_ret[bench_ret.index >= port_fixed.index[0]]
    else:
        bench_ret = None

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
        "The synthetic chart below is NOT this number — see the note under the chart."
    )
    st.divider()

    # ── Synthetic cumulative return (fixed current weights) ───────────────────
    st.subheader("Cumulative Return (synthetic)")
    st.caption(
        "**Why this differs from your actual return:** this chart applies your "
        "*current* weights to all historical dates — as if you had always held "
        "exactly today's portfolio. Stocks you bought recently at already-high "
        "prices are over-represented in the past, inflating the synthetic return. "
        "Use the IBKR P&L tiles above for your actual realised performance. "
        "The risk metrics (vol, correlation, beta, MCTR) are largely unaffected "
        "by this bias and remain the primary decision-making tools."
    )
    st.plotly_chart(
        cumulative_returns_chart(port_fixed, port_drift, bench_ret),
        use_container_width=True,
    )

    st.subheader("Drawdown")
    st.plotly_chart(underwater_chart(port_fixed), use_container_width=True)

    # Quick stats
    from src.analytics.risk_metrics import sharpe, max_drawdown, portfolio_vol, cov_matrix
    from src.analytics.returns import ann_return, ann_vol

    cov = cov_matrix(aligned, trading_days=252)
    pv = portfolio_vol(weights_aligned, cov)
    sr = sharpe(port_fixed, rf_annual=params["rf"])
    ar = ann_return(port_fixed)
    av = ann_vol(port_fixed)
    dd = max_drawdown(port_fixed).max_drawdown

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
