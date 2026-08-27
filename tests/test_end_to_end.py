"""
End-to-end golden test using MockIBAdapter.

Runs the full pipeline: mock positions → bars → returns → analytics → simulation.
Asserts that the key output metrics are numerically sensible (not NaN, in the
right range) without hard-coding exact values that would break on minor changes.

No IBKR connection is opened; the test uses MockIBAdapter throughout.
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.ibkr.mock import MockIBAdapter
from src.ibkr.portfolio import snapshot


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def mock_adapter():
    adapter = MockIBAdapter(seed=20260827, lookback_days=756)
    adapter.connect()
    return adapter


@pytest.fixture(scope="module")
def port_snapshot(mock_adapter):
    return snapshot(mock_adapter)


@pytest.fixture(scope="module")
def bars_and_report(mock_adapter, port_snapshot, tmp_path_factory):
    from src.data.cache import BarCache
    from src.ibkr.market_data import fetch_bars

    cache_dir = tmp_path_factory.mktemp("cache")
    cache = BarCache(cache_dir)

    symbols = list(port_snapshot.weights.index) + ["NVDA", "SPY"]
    symbols = list(dict.fromkeys(symbols))

    need_end = pd.Timestamp("2026-08-27")
    need_start = need_end - timedelta(days=756)

    bars_dict, report = fetch_bars(
        symbols,
        adapter=mock_adapter,
        cache=cache,
        need_start=need_start,
        need_end=need_end,
        price_source="ibkr",
    )
    return bars_dict, report


# ── Snapshot tests ────────────────────────────────────────────────────────────


def test_snapshot_has_positions(port_snapshot):
    assert not port_snapshot.positions.empty


def test_snapshot_weights_sum_to_one(port_snapshot):
    assert abs(port_snapshot.weights.sum() - 1.0) < 0.01


def test_snapshot_net_liq_positive(port_snapshot):
    assert port_snapshot.net_liquidation > 0


def test_snapshot_no_nan_weights(port_snapshot):
    assert not port_snapshot.weights.isna().any()


# ── Bars tests ────────────────────────────────────────────────────────────────


def test_bars_returned_for_all_symbols(bars_and_report, port_snapshot):
    bars_dict, _ = bars_and_report
    # All holdings should have bars
    for sym in port_snapshot.weights.index:
        assert sym in bars_dict, f"Missing bars for {sym}"


def test_bars_have_required_columns(bars_and_report):
    bars_dict, _ = bars_and_report
    for sym, df in bars_dict.items():
        for col in ("open", "high", "low", "close", "volume"):
            assert col in df.columns, f"{sym} missing column {col}"


def test_bars_index_is_datetime(bars_and_report):
    bars_dict, _ = bars_and_report
    for sym, df in bars_dict.items():
        assert isinstance(df.index, pd.DatetimeIndex), f"{sym} has wrong index type"


def test_bars_have_enough_rows(bars_and_report):
    bars_dict, _ = bars_and_report
    for sym, df in bars_dict.items():
        assert len(df) >= 200, f"{sym} has only {len(df)} rows"


def test_fetch_report_all_succeeded(bars_and_report):
    _, report = bars_and_report
    for sym, info in report.per_symbol.items():
        assert info.status != "failed", f"{sym}: {info.error}"


# ── Returns and analytics tests ───────────────────────────────────────────────


@pytest.fixture(scope="module")
def returns_and_weights(bars_and_report, port_snapshot):
    from src.analytics.returns import build_returns_matrix, align_returns, portfolio_return_series
    from config.settings import RebalanceMode

    bars_dict, _ = bars_and_report
    holdings = [s for s in port_snapshot.weights.index if s in bars_dict]

    bar_frames = {s: bars_dict[s] for s in holdings}
    returns_raw = build_returns_matrix(bar_frames)
    aligned, align_report = align_returns(returns_raw, protect=())

    weights = port_snapshot.weights.reindex(aligned.columns).fillna(0.0)
    wsum = weights.sum()
    if wsum > 0:
        weights = weights / wsum

    port_ret = portfolio_return_series(aligned, weights, mode=RebalanceMode.FIXED)
    return aligned, weights, port_ret, align_report


def test_alignment_report_has_binding_symbol(returns_and_weights):
    _, _, _, align_report = returns_and_weights
    assert align_report.binding_symbol is not None


def test_portfolio_return_series_no_nan(returns_and_weights):
    _, _, port_ret, _ = returns_and_weights
    assert not port_ret.isna().any()


def test_portfolio_return_series_length(returns_and_weights):
    _, _, port_ret, _ = returns_and_weights
    assert len(port_ret) >= 200


# ── Risk metrics tests ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def risk_metrics(returns_and_weights):
    from src.analytics.risk_metrics import (
        sharpe, sortino, max_drawdown, var_historical, cvar_historical,
        cov_matrix, portfolio_vol, mctr,
    )

    aligned, weights, port_ret, _ = returns_and_weights
    rf = 0.04

    cov = cov_matrix(aligned, trading_days=252)
    return {
        "sharpe":   sharpe(port_ret, rf_annual=rf),
        "sortino":  sortino(port_ret, mar_annual=rf),
        "drawdown": max_drawdown(port_ret),
        "var_95":   var_historical(port_ret, 0.95),
        "cvar_95":  cvar_historical(port_ret, 0.95),
        "cov":      cov,
        "pvol":     portfolio_vol(weights, cov),
        "mctr_df":  mctr(weights, cov),
    }


def test_sharpe_is_finite(risk_metrics):
    assert math.isfinite(risk_metrics["sharpe"])


def test_sortino_is_finite(risk_metrics):
    assert math.isfinite(risk_metrics["sortino"])


def test_max_drawdown_negative(risk_metrics):
    assert risk_metrics["drawdown"].max_drawdown < 0


def test_var_positive(risk_metrics):
    assert risk_metrics["var_95"] > 0


def test_cvar_ge_var(risk_metrics):
    assert risk_metrics["cvar_95"] >= risk_metrics["var_95"]


def test_portfolio_vol_positive(risk_metrics):
    assert risk_metrics["pvol"] > 0


def test_mctr_euler_identity(risk_metrics):
    mctr_df = risk_metrics["mctr_df"]
    pvol = risk_metrics["pvol"]
    assert abs(mctr_df["mctr"].sum() - pvol) < 1e-10


def test_mctr_pct_sum_to_one(risk_metrics):
    mctr_df = risk_metrics["mctr_df"]
    assert abs(mctr_df["pct_contribution"].sum() - 1.0) < 1e-10


# ── Fit metrics tests ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def fit_metrics(returns_and_weights, bars_and_report):
    from src.analytics.fit_metrics import (
        correlation,
        portfolio_relative_alpha,
        downside_beta,
        drawdown_overlap,
    )
    from src.analytics.returns import build_returns_matrix, align_returns, portfolio_return_series
    from config.settings import RebalanceMode

    bars_dict, _ = bars_and_report
    aligned, weights, port_ret, _ = returns_and_weights

    # Use NVDA as candidate
    candidate = "NVDA"
    if candidate not in bars_dict:
        pytest.skip("NVDA bars not available in mock")

    cand_bars = {"NVDA": bars_dict["NVDA"]}
    cand_returns_raw = build_returns_matrix(cand_bars)
    all_returns = pd.concat([aligned, cand_returns_raw], axis=1)
    all_aligned, _ = align_returns(all_returns, protect=(candidate,))

    if candidate not in all_aligned.columns:
        pytest.skip("NVDA was dropped during alignment")

    cand_ret = all_aligned[candidate]
    port_ret_aligned = portfolio_return_series(
        all_aligned.drop(columns=[candidate]),
        weights.reindex(all_aligned.drop(columns=[candidate]).columns).fillna(0.0),
        mode=RebalanceMode.FIXED,
    )

    return {
        "corr":     correlation(cand_ret, port_ret_aligned),
        "alpha":    portfolio_relative_alpha(cand_ret, port_ret_aligned, rf_annual=0.04),
        "db":       downside_beta(cand_ret, port_ret_aligned),
        "dd_ov":    drawdown_overlap(cand_ret, port_ret_aligned),
    }


def test_correlation_in_range(fit_metrics):
    corr = fit_metrics["corr"].pearson
    assert -1.0 <= corr <= 1.0


def test_alpha_result_has_t_stat(fit_metrics):
    alpha_res = fit_metrics["alpha"]
    assert math.isfinite(alpha_res.t_alpha)


def test_appraisal_ratio_finite(fit_metrics):
    ar = fit_metrics["alpha"].appraisal_ratio
    assert math.isfinite(ar)


def test_downside_beta_has_n_days(fit_metrics):
    db = fit_metrics["db"]
    assert db.n_days > 0


def test_drawdown_overlap_jaccard_in_range(fit_metrics):
    j = fit_metrics["dd_ov"].jaccard
    assert 0.0 <= j <= 1.0


# ── Simulation tests ──────────────────────────────────────────────────────────


def test_simulation_runs_without_error(bars_and_report, port_snapshot):
    from src.analytics.returns import build_returns_matrix, align_returns
    from src.analytics.simulator import proposed_weights, simulate
    from config.settings import Funding

    bars_dict, _ = bars_and_report
    candidate = "NVDA"

    if candidate not in bars_dict:
        pytest.skip("NVDA bars not available")

    holdings = [s for s in port_snapshot.weights.index if s in bars_dict]
    bar_frames = {s: bars_dict[s] for s in holdings + [candidate]}
    returns_raw = build_returns_matrix(bar_frames)
    aligned, _ = align_returns(returns_raw, protect=(candidate,))

    if candidate not in aligned.columns:
        pytest.skip("NVDA dropped during alignment")

    weights = port_snapshot.weights.reindex(
        [c for c in aligned.columns if c != candidate]
    ).fillna(0.0)
    wsum = weights.sum()
    if wsum > 0:
        weights = weights / wsum

    alloc = proposed_weights(
        weights,
        candidate,
        portfolio_value=port_snapshot.net_liquidation,
        amount=10_000.0,
        funding=Funding.PRO_RATA,
    )
    result = simulate(aligned, alloc, rf_annual=0.04)

    assert result.before is not None
    assert result.after is not None
    assert math.isfinite(result.before.sharpe) or math.isnan(result.before.sharpe)
    assert math.isfinite(result.after.sharpe) or math.isnan(result.after.sharpe)


def test_simulation_delta_table_has_expected_columns(bars_and_report, port_snapshot):
    from src.analytics.returns import build_returns_matrix, align_returns
    from src.analytics.simulator import proposed_weights, simulate
    from config.settings import Funding

    bars_dict, _ = bars_and_report
    candidate = "NVDA"
    if candidate not in bars_dict:
        pytest.skip()

    holdings = [s for s in port_snapshot.weights.index if s in bars_dict]
    bar_frames = {s: bars_dict[s] for s in holdings + [candidate]}
    returns_raw = build_returns_matrix(bar_frames)
    aligned, _ = align_returns(returns_raw, protect=(candidate,))
    if candidate not in aligned.columns:
        pytest.skip()

    weights = port_snapshot.weights.reindex(
        [c for c in aligned.columns if c != candidate]
    ).fillna(0.0)
    wsum = weights.sum()
    if wsum > 0:
        weights = weights / wsum

    alloc = proposed_weights(
        weights, candidate,
        portfolio_value=port_snapshot.net_liquidation,
        amount=10_000.0, funding=Funding.PRO_RATA,
    )
    result = simulate(aligned, alloc, rf_annual=0.04)
    df = result.to_frame()
    for col in ("before", "after", "delta"):
        assert col in df.columns, f"Missing column: {col}"
