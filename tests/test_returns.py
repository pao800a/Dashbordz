"""
Tests for src/analytics/returns.py.

All assertions on numeric formulas use closed-form expected values computed
by hand, so a wrong formula fails rather than just "approximately passing".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analytics.returns import (
    AlignmentReport,
    align_returns,
    ann_return,
    ann_vol,
    build_returns_matrix,
    cumulative,
    daily_rf,
    excess_returns,
    portfolio_return_series,
    to_returns,
    underwater,
)

RNG = np.random.default_rng(20260827)

# ── Fixtures ──────────────────────────────────────────────────────────────────


def make_dates(n: int, start: str = "2022-01-03") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n, name="date")


def make_returns(n: int = 252, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.001, 0.015, n)
    return pd.Series(r, index=make_dates(n), name="A")


# ── daily_rf ─────────────────────────────────────────────────────────────────


def test_daily_rf_roundtrip():
    """Compounding daily_rf over 252 days should recover rf_annual."""
    rf = 0.04
    rd = daily_rf(rf, trading_days=252)
    assert abs((1.0 + rd) ** 252 - 1.0 - rf) < 1e-12


def test_daily_rf_known_value():
    rf = 0.04
    expected = (1.04) ** (1.0 / 252) - 1.0
    assert abs(daily_rf(rf) - expected) < 1e-15


def test_daily_rf_zero():
    assert daily_rf(0.0) == 0.0


def test_daily_rf_not_linear():
    """Geometric de-annualisation differs from rf / 252."""
    rf = 0.05
    assert abs(daily_rf(rf) - rf / 252) > 1e-9


# ── to_returns ────────────────────────────────────────────────────────────────


def test_to_returns_simple_known():
    prices = pd.Series([100.0, 110.0, 99.0], index=make_dates(3))
    r = to_returns(prices)
    assert len(r) == 2
    assert abs(r.iloc[0] - 0.10) < 1e-12
    # (99 - 110) / 110 = -11/110 = -0.1
    assert abs(r.iloc[1] - (-11.0 / 110.0)) < 1e-12


def test_to_returns_drops_first_row():
    prices = pd.Series([100.0] * 10, index=make_dates(10))
    r = to_returns(prices)
    assert len(r) == 9


def test_to_returns_series_and_dataframe():
    dates = make_dates(5)
    prices = pd.DataFrame({"A": [100, 102, 101, 103, 100]}, index=dates, dtype=float)
    r = to_returns(prices)
    assert r.shape == (4, 1)
    assert abs(r["A"].iloc[0] - 0.02) < 1e-12


# ── ann_return ────────────────────────────────────────────────────────────────


def test_ann_return_geo_constant():
    """Constant 0.1% per day for 252 days."""
    r = pd.Series([0.001] * 252, index=make_dates(252))
    expected = 1.001**252 - 1.0
    assert abs(ann_return(r) - expected) < 1e-12


def test_ann_return_geo_alternating():
    """[+10%, -10%] repeated: (0.99)^(n/2) where n=total."""
    n = 252
    r_vals = [0.10, -0.10] * (n // 2)
    r = pd.Series(r_vals, index=make_dates(n))
    # prod = (1.1 * 0.9) ^ (n/2) = 0.99^126
    expected = (0.99 ** (n / 2)) ** (252 / n) - 1.0
    # Equivalently: 0.99^126 annualised over 252 days = 0.99^126^(252/252)-1 = 0.99^126-1
    assert abs(ann_return(r) - (0.99**126 - 1.0)) < 1e-12


def test_ann_return_arithmetic():
    r = pd.Series([0.01, 0.02, 0.03], index=make_dates(3))
    expected = 0.02 * 252.0  # mean * 252
    assert abs(ann_return(r, method="arithmetic") - expected) < 1e-12


def test_ann_return_empty():
    assert math.isnan(ann_return(pd.Series(dtype=float)))


# ── ann_vol ───────────────────────────────────────────────────────────────────


def test_ann_vol_known():
    r = pd.Series([0.01, 0.02, 0.03], index=make_dates(3))
    expected = r.std(ddof=1) * math.sqrt(252)
    assert abs(ann_vol(r) - expected) < 1e-12


def test_ann_vol_three_points():
    """std([0.01,0.02,0.03], ddof=1) = 0.01; annualised = 0.01 * sqrt(252)."""
    r = pd.Series([0.01, 0.02, 0.03], index=make_dates(3))
    assert abs(ann_vol(r) - 0.01 * math.sqrt(252)) < 1e-12


def test_ann_vol_constant_is_nearly_zero():
    """Constant series has std(ddof=1) near machine epsilon; annualised vol is near 0."""
    r = pd.Series([0.005] * 100, index=make_dates(100))
    # With ddof=1 and a perfectly constant series the std is not exactly 0
    # (floating-point precision), but should be negligibly small.
    assert ann_vol(r) < 1e-12


# ── excess_returns ────────────────────────────────────────────────────────────


def test_excess_returns_matches_daily_rf():
    r = make_returns(100)
    rf = 0.04
    exc = excess_returns(r, rf)
    rd = daily_rf(rf)
    assert abs((r - exc - rd).abs().max()) < 1e-15


# ── cumulative and underwater ─────────────────────────────────────────────────


def test_cumulative_known():
    r = pd.Series([0.10, -0.10], index=make_dates(2))
    c = cumulative(r)
    assert abs(c.iloc[0] - 1.10) < 1e-12
    assert abs(c.iloc[1] - 1.10 * 0.90) < 1e-12


def test_underwater_all_zeros():
    r = pd.Series([0.0] * 10, index=make_dates(10))
    uw = underwater(r)
    assert (uw.abs() < 1e-12).all()


def test_underwater_known_drawdown():
    # Prices: 100, 120, 90, 150 → returns: 0.2, -0.25, 0.6667
    prices = pd.Series([100.0, 120.0, 90.0, 150.0], index=make_dates(4))
    r = to_returns(prices)
    uw = underwater(r)
    # At date[1] (price 90): cum = 1.2 * 0.75 = 0.9; hwm = 1.2; uw = 0.9/1.2 - 1 = -0.25
    assert abs(uw.iloc[1] - (-0.25)) < 1e-12
    # At date[2] (price 150): cum = 0.9 * (150/90) = 1.5; hwm = 1.5; uw = 0
    assert abs(uw.iloc[2]) < 1e-12


# ── build_returns_matrix ──────────────────────────────────────────────────────


def test_build_returns_matrix_shape():
    dates = make_dates(20)
    bars = {
        "A": pd.DataFrame({"close": np.linspace(100, 120, 20)}, index=dates),
        "B": pd.DataFrame({"close": np.linspace(50, 60, 20)}, index=dates),
    }
    rm = build_returns_matrix(bars)
    assert rm.shape == (19, 2)
    assert list(rm.columns) == ["A", "B"]
    assert rm.index.name == "date"


def test_build_returns_matrix_columns_sorted():
    dates = make_dates(10)
    bars = {
        "Z": pd.DataFrame({"close": np.ones(10) * 100.0}, index=dates),
        "A": pd.DataFrame({"close": np.ones(10) * 50.0}, index=dates),
    }
    rm = build_returns_matrix(bars)
    assert list(rm.columns) == ["A", "Z"]


def test_build_returns_matrix_empty():
    assert build_returns_matrix({}).empty


# ── align_returns ─────────────────────────────────────────────────────────────


def _make_returns_matrix(specs: dict[str, int], total: int = 500) -> pd.DataFrame:
    """Create a returns matrix where each symbol starts `lag` days late."""
    dates = make_dates(total)
    cols = {}
    for sym, lag in specs.items():
        vals = np.full(total, np.nan)
        rng = np.random.default_rng(hash(sym) % (2**31))
        vals[lag:] = rng.normal(0.001, 0.01, total - lag)
        cols[sym] = vals
    return pd.DataFrame(cols, index=dates)


def test_align_drops_low_coverage():
    """A symbol with < min_coverage (0.60) is dropped (unless protected)."""
    rm = _make_returns_matrix({"A": 0, "B": 0, "SHORT": 420}, total=500)
    # SHORT has coverage = (500 - 420) / 500 = 0.16 → dropped
    aligned, report = align_returns(rm, min_coverage=0.60)
    assert "SHORT" in report.dropped
    assert "SHORT" not in aligned.columns


def test_align_protects_candidate():
    """A symbol in `protect` is never dropped regardless of coverage."""
    rm = _make_returns_matrix({"A": 0, "CAND": 420}, total=500)
    aligned, report = align_returns(rm, min_coverage=0.60, protect=["CAND"])
    assert "CAND" not in report.dropped
    assert "CAND" in aligned.columns


def test_align_zero_nans():
    """After alignment the frame must contain zero NaNs."""
    rm = _make_returns_matrix({"A": 0, "B": 50, "C": 100}, total=300)
    aligned, _ = align_returns(rm, min_coverage=0.50)
    assert not aligned.isnull().any().any()


def test_align_binding_symbol():
    """The symbol with the latest start date is the binding symbol."""
    rm = _make_returns_matrix({"EARLY": 0, "LATE": 200}, total=400)
    aligned, report = align_returns(rm, min_coverage=0.50)
    assert report.binding_symbol == "LATE"


def test_align_dropped_weight():
    rm = _make_returns_matrix({"A": 0, "TINY": 450}, total=500)
    weights = pd.Series({"A": 0.80, "TINY": 0.20})
    aligned, report = align_returns(rm, min_coverage=0.60, weights=weights)
    assert abs(report.dropped_weight - 0.20) < 1e-9


def test_align_n_effective():
    """n_effective matches the length of the aligned frame."""
    rm = _make_returns_matrix({"A": 0, "B": 0}, total=100)
    aligned, report = align_returns(rm)
    assert report.n_effective == len(aligned)


def test_align_start_end_clip():
    rm = _make_returns_matrix({"A": 0, "B": 0}, total=252)
    dates = rm.index
    aligned, _ = align_returns(rm, start=dates[50], end=dates[149])
    assert len(aligned) == 100


# ── portfolio_return_series ───────────────────────────────────────────────────


def test_portfolio_return_fixed_exact():
    """FIXED mode: r_p = returns @ weights exactly (linear algebra identity)."""
    n = 200
    dates = make_dates(n)
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 3)),
        columns=["A", "B", "C"],
        index=dates,
    )
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    r_p = portfolio_return_series(ret, w)
    expected = (ret * w.values).sum(axis=1)
    assert (r_p - expected).abs().max() < 1e-12


def test_portfolio_return_log_differs():
    """Log-return weighted sum != simple-return weighted sum for the same data.

    This test documents WHY simple returns are mandatory for portfolio aggregation.
    """
    n = 100
    dates = make_dates(n)
    prices = pd.DataFrame(
        np.exp(np.cumsum(RNG.normal(0.001, 0.01, (n + 1, 2)), axis=0)),
        columns=["A", "B"],
        index=make_dates(n + 1),
    )
    simple_r = to_returns(prices, method="simple")
    log_r = to_returns(prices, method="log")
    w = pd.Series({"A": 0.6, "B": 0.4})

    r_p_simple = portfolio_return_series(simple_r, w)
    r_p_log = (log_r * w.values).sum(axis=1)

    # They MUST differ — if they were equal the test (and the docstring) would be wrong
    assert (r_p_simple - r_p_log).abs().max() > 1e-6


def test_portfolio_return_drift_buy_and_hold():
    """DRIFT mode: after two periods with known returns, verify dollar value."""
    # 2 assets, 2 periods, known returns
    dates = make_dates(2)
    ret = pd.DataFrame(
        {"A": [0.10, 0.05], "B": [-0.10, 0.20]},
        index=dates,
    )
    w = pd.Series({"A": 0.5, "B": 0.5})
    r_p = portfolio_return_series(ret, w, mode="drift")

    # Period 0: r_p = 0.5*0.1 + 0.5*(-0.1) = 0.0
    assert abs(r_p.iloc[0] - 0.0) < 1e-12
    # Period 1:
    #   A value: 0.5 * 1.10 * 1.05 = 0.5775
    #   B value: 0.5 * 0.90 * 1.20 = 0.54
    #   total_t1 = 1.1175, total_t0 = 1.0 (first period value)
    # Wait — cumulative starts from first-period return:
    #   cum_A: [1.1, 1.1*1.05=1.155]
    #   cum_B: [0.9, 0.9*1.2=1.08]
    # value at t=0: A=0.5*1.1=0.55, B=0.5*0.9=0.45, total=1.0
    # value at t=1: A=0.5*1.155=0.5775, B=0.5*1.08=0.54, total=1.1175
    # r_p[1] = 1.1175 / 1.0 - 1 = 0.1175
    assert abs(r_p.iloc[1] - 0.1175) < 1e-12


def test_portfolio_return_weights_sum_not_1_warns():
    n = 50
    dates = make_dates(n)
    ret = pd.DataFrame(
        {"A": RNG.normal(0.001, 0.01, n), "B": RNG.normal(0.001, 0.01, n)},
        index=dates,
    )
    w = pd.Series({"A": 0.6, "B": 0.6})  # sums to 1.2
    import warnings

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        portfolio_return_series(ret, w)
        assert any("Normalising" in str(x.message) for x in w_list)
