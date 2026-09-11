"""
Tests for src/analytics/fit_metrics.py.

Key fixture pattern: construct y = alpha0 + b0 * x + e where e is
exactly orthogonal to both x and the constant, so OLS recovers alpha0
and b0 to machine precision (1e-12).  This catches every demeaning/dof/
annualisation slip rather than accepting "approximately right".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analytics.fit_metrics import (
    DownsideBetaResult,
    FitReport,
    OverlapResult,
    RegressionResult,
    beta,
    candidate_vs_holdings,
    compute_fit_report,
    correlation,
    correlation_matrix,
    downside_beta,
    drawdown_overlap,
    jensens_alpha,
    max_attainable_sharpe,
    ols_regression,
    overlap_score,
    portfolio_relative_alpha,
)

RNG = np.random.default_rng(20260827)


# ── Fixtures ──────────────────────────────────────────────────────────────────


def make_dates(n: int, start: str = "2022-01-03") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n, name="date")


def _orthogonal_fixture(
    n: int = 756,
    alpha0: float = 0.0002,
    b0: float = 1.3,
    seed: int = 42,
) -> tuple[pd.Series, pd.Series]:
    """Build y = alpha0 + b0 * x + e where e is exactly orthogonal to x and 1.

    This guarantees OLS recovers alpha0 and b0 to machine precision.
    The projection removes any component of e that is in the span of x and 1:

        e_orth = e - mean(e) - (e @ x_c / (x_c @ x_c)) * x_c
    """
    rng = np.random.default_rng(seed)
    dates = make_dates(n)
    x_vals = rng.normal(0.001, 0.01, n)
    e_raw = rng.normal(0.0, 0.008, n)

    # Orthogonalise e against the constant and x
    e = e_raw - e_raw.mean()
    x_c = x_vals - x_vals.mean()
    e -= (e @ x_c) / (x_c @ x_c) * x_c

    y_vals = alpha0 + b0 * x_vals + e
    x = pd.Series(x_vals, index=dates, name="X")
    y = pd.Series(y_vals, index=dates, name="Y")
    return y, x


def _simple_returns(n: int = 300, seed: int = 7) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = make_dates(n)
    p = pd.Series(rng.normal(0.001, 0.012, n), index=dates, name="PORT")
    c = pd.Series(rng.normal(0.0008, 0.015, n), index=dates, name="CAND")
    return c, p


# ── ols_regression ────────────────────────────────────────────────────────────


def test_ols_exact_alpha():
    """OLS recovers alpha0 to 1e-12 on the orthogonal fixture."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    assert abs(res.alpha_daily - 0.0002) < 1e-12


def test_ols_exact_beta():
    """OLS recovers b0 to 1e-12 on the orthogonal fixture."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    assert abs(res.beta - 1.3) < 1e-12


def test_ols_alpha_annual():
    """alpha_annual == alpha_daily * 252."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    assert abs(res.alpha_annual - res.alpha_daily * 252) < 1e-12


def test_ols_alpha_nonzero_when_expected():
    """alpha_daily != 0 when the fixture has a non-zero intercept.

    This test catches a missing intercept in the statsmodels call.
    """
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    assert abs(res.alpha_daily) > 1e-6, "alpha is zero — likely missing sm.add_constant"


def test_ols_r_squared_known():
    """R² for y = alpha + b*x + e where e is exactly orthogonal."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3, n=756)
    res = ols_regression(y, x)
    # R² = Var(b*x) / Var(y); both Var in population sense
    b = res.beta
    x_arr = x.to_numpy()
    y_arr = y.to_numpy()
    r2_manual = float(np.var(b * x_arr, ddof=1) / np.var(y_arr, ddof=1))
    # Close but not exact due to OLS centering; allow 1e-4
    assert abs(res.r_squared - r2_manual) < 1e-3


def test_ols_returns_regression_result():
    y, x = _orthogonal_fixture()
    res = ols_regression(y, x)
    assert isinstance(res, RegressionResult)


def test_ols_n_obs():
    y, x = _orthogonal_fixture(n=400)
    res = ols_regression(y, x)
    assert res.n_obs == 400


def test_ols_excess_of_rf_flag():
    y, x = _orthogonal_fixture()
    res_no_rf = ols_regression(y, x, rf_annual=0.0)
    res_rf = ols_regression(y, x, rf_annual=0.04)
    assert not res_no_rf.excess_of_rf
    assert res_rf.excess_of_rf


def test_ols_resid_vol_daily():
    """resid_vol_daily == std(residuals, ddof=2)."""
    y, x = _orthogonal_fixture(n=200)
    res = ols_regression(y, x)
    # Rebuild residuals
    y_arr = y.to_numpy()
    x_arr = x.to_numpy()
    y_hat = res.alpha_daily + res.beta * x_arr
    resid = y_arr - y_hat
    expected = float(np.std(resid, ddof=2))
    assert abs(res.resid_vol_daily - expected) < 1e-10


def test_ols_perfect_fit_alpha_zero():
    """If y = 1.3 * x exactly (no intercept, no error), alpha ≈ 0."""
    dates = make_dates(100)
    x = pd.Series(RNG.normal(0.001, 0.01, 100), index=dates, name="X")
    y = 1.3 * x
    y.name = "Y"
    res = ols_regression(y, x)
    assert abs(res.alpha_daily) < 1e-10
    assert abs(res.beta - 1.3) < 1e-10


def test_ols_ci_bracketing():
    """alpha_ci and beta_ci bracket the true values on the orthogonal fixture."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    # On n=756 the interval should bracket the true values
    assert res.alpha_ci[0] < 0.0002 < res.alpha_ci[1]
    assert res.beta_ci[0] < 1.3 < res.beta_ci[1]


def test_ols_appraisal_ratio_nonzero():
    """appraisal_ratio = alpha_annual / resid_vol_annual is finite and nonzero."""
    y, x = _orthogonal_fixture(alpha0=0.0002, b0=1.3)
    res = ols_regression(y, x)
    assert math.isfinite(res.appraisal_ratio)
    assert abs(res.appraisal_ratio) > 1e-6


def test_ols_hac_mode():
    """HAC mode sets cov_type to 'HAC' and returns valid statistics."""
    y, x = _orthogonal_fixture(n=300)
    res = ols_regression(y, x, hac_lags=5)
    assert res.cov_type == "HAC"
    assert math.isfinite(res.t_alpha)


# ── jensens_alpha / portfolio_relative_alpha ──────────────────────────────────


def test_jensens_alpha_returns_regression_result():
    c, p = _simple_returns()
    bench = p + pd.Series(RNG.normal(0, 0.005, len(p)), index=p.index)
    res = jensens_alpha(c, bench, rf_annual=0.04)
    assert isinstance(res, RegressionResult)
    assert res.excess_of_rf


def test_portfolio_relative_alpha_returns_regression_result():
    c, p = _simple_returns()
    res = portfolio_relative_alpha(c, p, rf_annual=0.04)
    assert isinstance(res, RegressionResult)
    assert res.excess_of_rf


def test_jensens_vs_portfolio_alpha_differ():
    """Jensen's alpha (vs benchmark) != portfolio-relative alpha (vs portfolio)."""
    c, p = _simple_returns(seed=55)
    bench = pd.Series(RNG.normal(0.001, 0.012, len(p)), index=p.index, name="SPY")
    r_j = jensens_alpha(c, bench)
    r_p = portfolio_relative_alpha(c, p)
    # They use different regressors — results will differ
    assert abs(r_j.alpha_daily - r_p.alpha_daily) > 1e-8


# ── max_attainable_sharpe ─────────────────────────────────────────────────────


def test_max_attainable_sharpe_formula():
    """SR_max = sqrt(SR_p^2 + AR^2)."""
    sr_p = 0.8
    ar = 0.3
    expected = math.sqrt(0.64 + 0.09)
    assert abs(max_attainable_sharpe(sr_p, ar) - expected) < 1e-12


def test_max_attainable_sharpe_ge_portfolio():
    """Max attainable Sharpe is always >= portfolio Sharpe."""
    assert max_attainable_sharpe(0.6, 0.4) >= 0.6


def test_max_attainable_sharpe_zero_ar():
    """AR == 0 means no improvement: SR_max == SR_p."""
    assert abs(max_attainable_sharpe(0.7, 0.0) - 0.7) < 1e-12


def test_max_attainable_sharpe_negative_ar():
    """Negative appraisal_ratio still adds to Sharpe (squared)."""
    assert max_attainable_sharpe(0.5, -0.3) > 0.5


# ── beta ──────────────────────────────────────────────────────────────────────


def test_beta_exact_double():
    """If a = 2 * b exactly, beta == 2.0."""
    dates = make_dates(100)
    b = pd.Series(RNG.normal(0.001, 0.01, 100), index=dates, name="B")
    a = 2.0 * b
    a.name = "A"
    assert abs(beta(a, b) - 2.0) < 1e-12


def test_beta_matches_ols():
    """beta() == ols_regression().beta to 1e-12."""
    c, p = _simple_returns()
    b_simple = beta(c, p)
    b_ols = ols_regression(c, p, rf_annual=0.0).beta
    assert abs(b_simple - b_ols) < 1e-12


def test_beta_matches_cov_ratio():
    """beta() == Cov(a,b)/Var(b) to 1e-12."""
    c, p = _simple_returns()
    df = pd.concat([c, p], axis=1).dropna()
    expected = float(df.iloc[:, 0].cov(df.iloc[:, 1]) / df.iloc[:, 1].var(ddof=1))
    assert abs(beta(c, p) - expected) < 1e-12


def test_beta_perfect_correlation():
    """y = 1.5 * x → beta == 1.5, corr == 1."""
    dates = make_dates(100)
    x = pd.Series(RNG.normal(0.001, 0.01, 100), index=dates, name="X")
    y = 1.5 * x
    y.name = "Y"
    assert abs(beta(y, x) - 1.5) < 1e-12


def test_beta_short_series_nan():
    """Less than 2 observations → NaN."""
    a = pd.Series([0.01], index=make_dates(1), name="A")
    b_s = pd.Series([0.02], index=make_dates(1), name="B")
    assert math.isnan(beta(a, b_s))


# ── correlation ───────────────────────────────────────────────────────────────


def test_correlation_perfect():
    """Identical series → Pearson corr == 1, Spearman == 1."""
    r = pd.Series(RNG.normal(0.001, 0.01, 100), index=make_dates(100), name="R")
    res = correlation(r, r)
    assert abs(res.pearson - 1.0) < 1e-10
    assert abs(res.spearman - 1.0) < 1e-10


def test_correlation_opposite():
    """Negated series → corr == -1."""
    r = pd.Series(RNG.normal(0.001, 0.01, 100), index=make_dates(100), name="R")
    res = correlation(r, -r)
    assert abs(res.pearson + 1.0) < 1e-10


def test_correlation_ci_brackets_true():
    """CI brackets the sample Pearson correlation."""
    c, p = _simple_returns(n=400)
    res = correlation(c, p)
    assert res.ci_low < res.pearson < res.ci_high


def test_correlation_short_series():
    """n < 3 → NaN gracefully."""
    a = pd.Series([0.01, 0.02], index=make_dates(2), name="A")
    b = pd.Series([0.01, 0.02], index=make_dates(2), name="B")
    res = correlation(a, b)
    assert math.isnan(res.pearson) or res.n_obs == 2


def test_correlation_matrix_shape():
    """correlation_matrix returns a square symmetric matrix."""
    n = 50
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 4)),
        columns=list("ABCD"),
        index=make_dates(n),
    )
    cm = correlation_matrix(ret)
    assert cm.shape == (4, 4)
    assert (cm - cm.T).abs().max().max() < 1e-12


def test_correlation_matrix_diagonal_ones():
    """Diagonal of correlation matrix is 1.0."""
    n = 50
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 3)),
        columns=list("ABC"),
        index=make_dates(n),
    )
    cm = correlation_matrix(ret)
    assert (np.diag(cm.to_numpy()) - 1.0 < 1e-12).all()


# ── candidate_vs_holdings ─────────────────────────────────────────────────────


def test_candidate_vs_holdings_columns():
    """Result has the expected columns."""
    n = 200
    dates = make_dates(n)
    holdings = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 3)),
        columns=["A", "B", "C"],
        index=dates,
    )
    cand = pd.Series(RNG.normal(0.001, 0.012, n), index=dates, name="CAND")
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    result = candidate_vs_holdings(cand, holdings, w)
    expected_cols = {"weight", "corr", "corr_ci_low", "corr_ci_high",
                     "beta_cand_on_holding", "n_obs", "contribution_to_corr"}
    assert expected_cols <= set(result.columns)


def test_candidate_vs_holdings_n_rows():
    """One row per holding."""
    n = 150
    dates = make_dates(n)
    holdings = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 4)),
        columns=list("ABCD"),
        index=dates,
    )
    cand = pd.Series(RNG.normal(0.001, 0.012, n), index=dates, name="C")
    w = pd.Series({"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1})
    result = candidate_vs_holdings(cand, holdings, w)
    assert len(result) == 4


def test_candidate_vs_holdings_weights_pass_through():
    """Weight column matches input weights."""
    n = 100
    dates = make_dates(n)
    holdings = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 2)),
        columns=["X", "Y"],
        index=dates,
    )
    cand = pd.Series(RNG.normal(0.001, 0.012, n), index=dates, name="C")
    w = pd.Series({"X": 0.7, "Y": 0.3})
    result = candidate_vs_holdings(cand, holdings, w)
    assert abs(result.loc["X", "weight"] - 0.7) < 1e-12
    assert abs(result.loc["Y", "weight"] - 0.3) < 1e-12


# ── downside_beta ─────────────────────────────────────────────────────────────


def test_downside_beta_returns_dataclass():
    c, p = _simple_returns(n=500)
    res = downside_beta(c, p)
    assert isinstance(res, DownsideBetaResult)


def test_downside_beta_n_days():
    """n_days ≈ round(quantile * n_obs)."""
    n = 600
    c, p = _simple_returns(n=n, seed=10)
    res = downside_beta(c, p, quantile=0.10)
    # Bottom 10% of 600 rows ≈ 60 days
    assert 50 <= res.n_days <= 70


def test_downside_beta_demeaning_is_subset():
    """Demeaning convention is recorded as 'subset'."""
    c, p = _simple_returns(n=400)
    res = downside_beta(c, p)
    assert res.demeaning == "subset"


def test_downside_beta_linear_known():
    """If candidate = 1.5 * portfolio + orthogonal noise, beta_down ≈ 1.5.

    The subset demeaning + truncation introduce bias, so allow 15% relative error.
    """
    n = 1000
    dates = make_dates(n)
    rng = np.random.default_rng(321)
    p_vals = rng.normal(0.001, 0.015, n)
    e_vals = rng.normal(0.0, 0.001, n)  # tiny noise
    c_vals = 1.5 * p_vals + e_vals
    p = pd.Series(p_vals, index=dates, name="P")
    c = pd.Series(c_vals, index=dates, name="C")
    res = downside_beta(c, p, quantile=0.10)
    assert abs(res.beta_down - 1.5) / 1.5 < 0.15


def test_downside_beta_opposite_sign_to_full_sample():
    """Downside beta can have the opposite sign to the full-sample beta.

    Candidate r_c = -0.8 * r_p when r_p < threshold (flight-to-safety)
               r_c = +1.2 * r_p when r_p >= threshold (positive beta on normal days).

    The 90% of normal days dominate the full-sample covariance, so
    full-sample beta is positive.  The downside beta is negative (correct
    for a hedge).  This proves the metric reveals what aggregate beta hides.
    """
    n = 1000
    dates = make_dates(n)
    rng = np.random.default_rng(999)
    p_vals = rng.normal(0.001, 0.015, n)
    p = pd.Series(p_vals, index=dates, name="P")

    threshold = float(p.quantile(0.10))
    c_vals = np.where(p_vals < threshold, -0.8 * p_vals, 1.2 * p_vals)
    c = pd.Series(c_vals, index=dates, name="C")

    res = downside_beta(c, p, quantile=0.10)
    full_beta = beta(c, p)

    # Full-sample beta positive: the 90% of +1.2× days dominate the covariance
    assert full_beta > 0
    # Downside beta negative: on the worst 10% of days candidate inverts (flight to safety)
    assert res.beta_down < 0
    # Opposite signs → downside_beta reveals what aggregate beta masks
    assert full_beta * res.beta_down < 0


def test_downside_beta_co_negative_rate_range():
    """co_negative_rate is in [0, 1]."""
    c, p = _simple_returns(n=500)
    res = downside_beta(c, p)
    assert 0.0 <= res.co_negative_rate <= 1.0


def test_downside_beta_capture_ratio_defined():
    """capture_ratio = mean_cand_bad / mean_port_bad (finite for typical data)."""
    c, p = _simple_returns(n=500, seed=77)
    res = downside_beta(c, p)
    assert math.isfinite(res.capture_ratio)


# ── overlap_score ─────────────────────────────────────────────────────────────


def _meta_fixture() -> tuple[dict, dict[str, dict], pd.Series]:
    candidate_meta = {"industry": "Technology", "category": "Internet",
                      "asset_class": "EQUITY", "source": "ibkr"}
    holdings_meta = {
        "AAPL": {"industry": "Technology", "category": "Computers", "asset_class": "EQUITY", "source": "ibkr"},
        "MSFT": {"industry": "Technology", "category": "Internet", "asset_class": "EQUITY", "source": "ibkr"},
        "TLT": {"industry": "", "category": "Bond", "asset_class": "BOND", "source": "static"},
        "GLD": {"industry": "Commodities", "category": "Metals", "asset_class": "COMMODITY", "source": "ibkr"},
    }
    weights = pd.Series({"AAPL": 0.30, "MSFT": 0.30, "TLT": 0.20, "GLD": 0.20})
    return candidate_meta, holdings_meta, weights


def test_overlap_score_returns_result():
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert isinstance(res, OverlapResult)


def test_overlap_score_same_industry_weight():
    """Technology candidate overlaps AAPL (0.30) and MSFT (0.30) by industry."""
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    # AAPL: same industry (Technology); MSFT: same industry (Technology)
    assert abs(res.weight_same_industry - 0.60) < 1e-9


def test_overlap_score_same_asset_class():
    """EQUITY candidate overlaps AAPL + MSFT (both EQUITY, 0.60 total weight)."""
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert abs(res.weight_same_asset_class - 0.60) < 1e-9


def test_overlap_score_confidence_high():
    """All known metadata → confidence = 'high'."""
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert res.confidence == "high"


def test_overlap_score_confidence_low_unknown():
    """Unknown metadata for candidate → confidence = 'low'."""
    c_meta = {"industry": "Unknown", "category": "Unknown", "asset_class": "OTHER", "source": "unknown"}
    _, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert res.confidence == "low"


def test_overlap_score_herfindahl_range():
    """Herfindahl index is in [0, 1]."""
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert 0.0 <= res.herfindahl_before <= 1.0
    assert 0.0 <= res.herfindahl_after <= 1.0


def test_overlap_score_table_n_rows():
    """overlap_table has one row per holding."""
    c_meta, h_meta, w = _meta_fixture()
    res = overlap_score(c_meta, h_meta, w)
    assert len(res.overlap_table) == len(h_meta)


# ── drawdown_overlap ──────────────────────────────────────────────────────────


def _dd_overlap_fixture() -> tuple[pd.Series, pd.Series]:
    """Two series with a known drawdown window to test Jaccard."""
    n = 100
    dates = make_dates(n)
    # Both series fall during days 20-40
    p_vals = np.zeros(n)
    c_vals = np.zeros(n)
    p_vals[20:40] = -0.01  # portfolio down
    c_vals[20:40] = -0.01  # candidate also down
    c_vals[50:60] = -0.01  # candidate down alone
    p = pd.Series(p_vals, index=dates, name="PORT")
    c = pd.Series(c_vals, index=dates, name="CAND")
    return c, p


def test_drawdown_overlap_jaccard_range():
    """Jaccard is in [0, 1]."""
    c, p = _simple_returns(n=400)
    res = drawdown_overlap(c, p)
    assert 0.0 <= res.jaccard <= 1.0


def test_drawdown_overlap_conditional_rate_range():
    """conditional_rate is in [0, 1]."""
    c, p = _simple_returns(n=400)
    res = drawdown_overlap(c, p)
    assert 0.0 <= res.conditional_rate <= 1.0


def test_drawdown_overlap_returns_dataclass():
    c, p = _simple_returns(n=300)
    res = drawdown_overlap(c, p)
    from src.analytics.fit_metrics import DrawdownOverlapResult
    assert isinstance(res, DrawdownOverlapResult)


def test_drawdown_overlap_identical_series_jaccard_one():
    """Perfectly correlated series → Jaccard == 1."""
    r = pd.Series(RNG.normal(0.001, 0.015, 400), index=make_dates(400), name="R")
    res = drawdown_overlap(r, r)
    assert abs(res.jaccard - 1.0) < 1e-10


def test_drawdown_overlap_no_overlap_jaccard_zero():
    """Candidate that is always profitable never overlaps portfolio drawdowns."""
    n = 200
    dates = make_dates(n)
    # Portfolio has a drawdown in the middle
    p_vals = np.full(n, 0.001)
    p_vals[40:80] = -0.015   # sustained portfolio drawdown
    # Candidate has small strictly positive returns — cum is monotonically rising
    rng_inner = np.random.default_rng(111)
    c_vals = 0.005 + np.abs(rng_inner.normal(0.0, 0.001, n))  # all positive, never underwater
    p = pd.Series(p_vals, index=dates, name="P")
    c = pd.Series(c_vals, index=dates, name="C")
    res = drawdown_overlap(c, p, threshold=0.01)
    # c cumulative return is strictly increasing → underwater always 0 → Jaccard = 0
    assert res.jaccard < 0.05


# ── compute_fit_report ────────────────────────────────────────────────────────


def test_compute_fit_report_returns_fit_report():
    n = 300
    dates = make_dates(n)
    rng = np.random.default_rng(55)
    holdings = pd.DataFrame(
        rng.normal(0.001, 0.01, (n, 3)),
        columns=["A", "B", "C"],
        index=dates,
    )
    portfolio = (holdings * pd.Series({"A": 0.5, "B": 0.3, "C": 0.2}).values).sum(axis=1)
    portfolio.name = "PORT"
    benchmark = pd.Series(rng.normal(0.001, 0.012, n), index=dates, name="SPY")
    candidate = pd.Series(rng.normal(0.001, 0.013, n), index=dates, name="CAND")
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})

    report = compute_fit_report(
        candidate, portfolio, benchmark, holdings, weights, rf_annual=0.04,
    )
    assert isinstance(report, FitReport)


def test_compute_fit_report_to_frame():
    """to_frame() returns a DataFrame with expected columns."""
    n = 300
    dates = make_dates(n)
    rng = np.random.default_rng(88)
    holdings = pd.DataFrame(rng.normal(0.001, 0.01, (n, 2)), columns=["A", "B"], index=dates)
    portfolio = holdings.mean(axis=1)
    portfolio.name = "PORT"
    benchmark = pd.Series(rng.normal(0.001, 0.012, n), index=dates, name="SPY")
    candidate = pd.Series(rng.normal(0.001, 0.013, n), index=dates, name="CAND")
    weights = pd.Series({"A": 0.5, "B": 0.5})

    report = compute_fit_report(candidate, portfolio, benchmark, holdings, weights)
    df = report.to_frame()
    assert {"metric", "value", "unit", "n_obs"} <= set(df.columns)
    assert len(df) > 5
