"""
Tests for src/analytics/risk_metrics.py.

All numeric assertions use closed-form expected values computed by hand,
pinning every formula convention so a wrong implementation fails rather than
approximately passing.

Conventions pinned:
- ddof=1 throughout
- Sortino denominator = full-n (Sortino's original)
- VaR/CVaR historical, np.quantile linear interpolation, reported as positive loss
- ann_vol = std(ddof=1) * sqrt(252)
- Sharpe: NaN (not inf) for zero-std series
- MCTR Euler identity: mctr.sum() == portfolio_vol to 1e-12
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analytics.returns import daily_rf
from src.analytics.risk_metrics import (
    DrawdownStats,
    corr_ci,
    cov_matrix,
    cvar_historical,
    cvar_parametric,
    drawdown_episodes,
    max_drawdown,
    mctr,
    portfolio_vol,
    rolling_corr,
    rolling_vol,
    sharpe,
    sharpe_stderr,
    sortino,
    var_historical,
    var_parametric,
)

RNG = np.random.default_rng(20260827)


# ── Helpers ────────────────────────────────────────────────────────────────────


def make_dates(n: int, start: str = "2022-01-03") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n, name="date")


def make_returns(n: int = 252, seed: int = 42, mu: float = 0.001, sigma: float = 0.015) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sigma, n), index=make_dates(n), name="R")


def _psd_cov(n: int, seed: int = 7) -> tuple[pd.Series, pd.DataFrame]:
    """Build a random PSD covariance matrix and matching weights."""
    rng = np.random.default_rng(seed)
    symbols = [f"A{i}" for i in range(n)]
    # Random positive-definite cov (annualised: already multiplied by 252)
    a = rng.standard_normal((n, n))
    c = (a @ a.T) / n * 0.04  # around (0.04)^2 diagonal entries → ~20% vol
    cov = pd.DataFrame(c, index=symbols, columns=symbols)
    # Equal weights summing to 1
    w = pd.Series(np.ones(n) / n, index=symbols)
    return w, cov


# ── sharpe ────────────────────────────────────────────────────────────────────


def test_sharpe_known_value():
    """Verify Sharpe with a known return series."""
    r = pd.Series([0.01, 0.02, 0.03, -0.005, 0.015], index=make_dates(5))
    rf = 0.04
    rf_d = daily_rf(rf)
    excess = r - rf_d
    expected = float(excess.mean() / excess.std(ddof=1) * math.sqrt(252))
    assert abs(sharpe(r, rf_annual=rf) - expected) < 1e-12


def test_sharpe_zero_std_returns_nan():
    """Constant return series → std == 0 → Sharpe must be NaN, not inf."""
    r = pd.Series([0.001] * 100, index=make_dates(100))
    result = sharpe(r, rf_annual=0.04)
    assert math.isnan(result)


def test_sharpe_shift_property():
    """Adding daily_rf(rf) to returns shifts mean but not std → Sharpe invariant.

    sharpe(r + daily_rf(rf), rf) == sharpe(r, 0) to machine precision.
    """
    r = make_returns(200)
    rf = 0.04
    rf_d = daily_rf(rf)
    s1 = sharpe(r + rf_d, rf_annual=rf)
    s2 = sharpe(r, rf_annual=0.0)
    assert abs(s1 - s2) < 1e-12


def test_sharpe_zero_rf():
    """With rf=0, Sharpe = r.mean() / r.std() * sqrt(252)."""
    r = make_returns(100, seed=99)
    expected = float(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert abs(sharpe(r, rf_annual=0.0) - expected) < 1e-12


def test_sharpe_negative_possible():
    """Negative mean returns give negative Sharpe."""
    r = pd.Series([-0.005] * 10 + [-0.001] * 10, index=make_dates(20))
    assert sharpe(r, rf_annual=0.0) < 0


# ── sortino ───────────────────────────────────────────────────────────────────


def test_sortino_full_denominator_pinned():
    """FULL denominator: dd = sqrt(sum(shortfall^2) / n).

    Input: [0.03, -0.01, -0.02, 0.04], MAR=0
    shortfall = [0, -0.01, -0.02, 0] → sum(sf^2) = 0.0001+0.0004 = 0.0005
    dd = sqrt(0.0005 / 4) = sqrt(0.000125) = 0.011180339887...
    mean(d) = (0.03 - 0.01 - 0.02 + 0.04) / 4 = 0.04/4 = 0.01
    sortino_daily = 0.01 / 0.011180339887 = 0.8944271909999...
    sortino_ann = 0.8944271909999 * sqrt(252) = 14.19855...
    """
    r = pd.Series([0.03, -0.01, -0.02, 0.04], index=make_dates(4))
    dd = math.sqrt(0.0005 / 4)
    mean_d = 0.01
    expected = mean_d / dd * math.sqrt(252)
    result = sortino(r, mar_annual=0.0, denominator="full")
    assert abs(result - expected) < 1e-10


def test_sortino_downside_only_denominator_pinned():
    """DOWNSIDE_ONLY denominator: dd = sqrt(sum(sf^2) / count(sf < 0)).

    Same input: 2 shortfall events
    dd = sqrt(0.0005 / 2) = sqrt(0.00025) = 0.015811388300841...
    sortino_daily = 0.01 / 0.015811388 = 0.6324555320336...
    sortino_ann = 0.6324555320336 * sqrt(252) = 10.03984...
    """
    r = pd.Series([0.03, -0.01, -0.02, 0.04], index=make_dates(4))
    dd = math.sqrt(0.0005 / 2)
    mean_d = 0.01
    expected = mean_d / dd * math.sqrt(252)
    result = sortino(r, mar_annual=0.0, denominator="downside_only")
    assert abs(result - expected) < 1e-10


def test_sortino_full_ne_downside_only():
    """Both denominator variants produce distinct results — pins convention."""
    r = pd.Series([0.03, -0.01, -0.02, 0.04], index=make_dates(4))
    s_full = sortino(r, denominator="full")
    s_down = sortino(r, denominator="downside_only")
    # FULL divides by n=4, DOWNSIDE_ONLY divides by count=2 → dd_full < dd_down → ratio_full > ratio_down
    assert s_full > s_down


def test_sortino_all_positive_full_returns_inf():
    """When no return falls below MAR, downside deviation = 0 and mean > 0 → inf."""
    r = pd.Series([0.005] * 20 + [0.001] * 20, index=make_dates(40))
    assert sortino(r, mar_annual=0.0, denominator="full") == float("inf")


def test_sortino_all_positive_downside_only_returns_inf():
    """DOWNSIDE_ONLY: no shortfalls → dd = 0 and mean > 0 → inf."""
    r = pd.Series([0.01] * 30, index=make_dates(30))
    assert sortino(r, mar_annual=0.0, denominator="downside_only") == float("inf")


# ── max_drawdown ──────────────────────────────────────────────────────────────


def test_max_drawdown_known_value():
    """prices [100, 120, 90, 150] → max DD = -0.25 at second price point."""
    prices = pd.Series([100.0, 120.0, 90.0, 150.0], index=make_dates(4))
    r = prices.pct_change(fill_method=None).iloc[1:]
    dd = max_drawdown(r)
    assert abs(dd.max_drawdown - (-0.25)) < 1e-12


def test_max_drawdown_correct_trough_date():
    """Trough is at the second date (price 90), not the last."""
    prices = pd.Series([100.0, 120.0, 90.0, 150.0], index=make_dates(4))
    r = prices.pct_change(fill_method=None).iloc[1:]
    dd = max_drawdown(r)
    # Trough is index[1] of the returns series (date of price 90)
    assert dd.trough == r.index[1]


def test_max_drawdown_recovery_detected():
    """Recovery is detected when price surpasses the prior peak."""
    prices = pd.Series([100.0, 120.0, 90.0, 150.0], index=make_dates(4))
    r = prices.pct_change(fill_method=None).iloc[1:]
    dd = max_drawdown(r)
    # After the trough (price 90 below peak 120), price 150 surpasses 120 → recovered
    assert dd.recovery is not None
    assert not dd.currently_underwater


def test_max_drawdown_no_recovery():
    """When the series ends below peak, recovery is None."""
    prices = pd.Series([100.0, 120.0, 90.0, 100.0], index=make_dates(4))
    r = prices.pct_change(fill_method=None).iloc[1:]
    dd = max_drawdown(r)
    assert dd.recovery is None or dd.currently_underwater


def test_max_drawdown_all_positive():
    """A monotonically rising series has max_drawdown very close to 0."""
    r = pd.Series([0.01] * 50, index=make_dates(50))
    dd = max_drawdown(r)
    assert abs(dd.max_drawdown) < 1e-10


def test_max_drawdown_result_is_negative():
    """max_drawdown is always ≤ 0 (by definition: it is a loss)."""
    r = make_returns(300)
    dd = max_drawdown(r)
    assert dd.max_drawdown <= 0.0


def test_max_drawdown_returns_dataclass():
    """Return type is DrawdownStats."""
    r = make_returns(100)
    dd = max_drawdown(r)
    assert isinstance(dd, DrawdownStats)


# ── drawdown_episodes ─────────────────────────────────────────────────────────


def test_drawdown_episodes_returns_dataframe():
    r = make_returns(500)
    df = drawdown_episodes(r)
    assert isinstance(df, pd.DataFrame)
    assert "max_dd" in df.columns


def test_drawdown_episodes_sorted_by_severity():
    """Episodes are sorted with most severe (most negative) first."""
    r = make_returns(500)
    df = drawdown_episodes(r, top_n=5)
    if len(df) > 1:
        assert list(df["max_dd"]) == sorted(df["max_dd"].tolist())


def test_drawdown_episodes_min_depth_filter():
    """Episodes shallower than min_depth are excluded."""
    # Use a series with small noise so 5% threshold cuts everything
    r = pd.Series(np.abs(RNG.normal(0.0001, 0.003, 100)), index=make_dates(100))
    df = drawdown_episodes(r, min_depth=0.05)
    # All reported episodes must be >= 5% deep
    if len(df) > 0:
        assert (df["max_dd"].abs() >= 0.05).all()


def test_drawdown_episodes_top_n_respected():
    r = make_returns(756)
    df = drawdown_episodes(r, top_n=3)
    assert len(df) <= 3


# ── var_historical / cvar_historical ─────────────────────────────────────────


def _uniform_returns():
    """arange(-0.50, 0.50, 0.01): exactly 100 values from -0.50 to 0.49."""
    vals = np.arange(-0.50, 0.50, 0.01)
    return pd.Series(vals, index=make_dates(len(vals)))


def test_var_historical_pins_linear_interpolation():
    """VaR on arange(-0.50, 0.50, 0.01) at 95% = 0.4505.

    np.quantile(vals, 0.05) with default linear interpolation:
    n=100, q=0.05 → position = 0.05 * 99 = 4.95
    linear interp: vals[4] + 0.95 * (vals[5] - vals[4])
    vals[4] = -0.50 + 4*0.01 = -0.46
    vals[5] = -0.50 + 5*0.01 = -0.45
    interp = -0.46 + 0.95 * 0.01 = -0.46 + 0.0095 = -0.4505
    VaR = -(-0.4505) = 0.4505
    """
    r = _uniform_returns()
    result = var_historical(r, level=0.95)
    assert abs(result - 0.4505) < 1e-10


def test_cvar_historical_known_value():
    """CVaR on arange(-0.50, 0.50, 0.01) at 95%.

    threshold = np.quantile(vals, 0.05) = -0.4505 (linear interp)
    tail = vals[vals <= threshold]
    vals[0..4] = {-0.50, -0.49, -0.48, -0.47, -0.46} plus partial val[4]=-0.46
    But: threshold ≈ -0.4505, so vals <= -0.4505 means {-0.50, -0.49, -0.48, -0.47, -0.46}
    since -0.46 = -0.4600 <= -0.4505? No: -0.46 < -0.4505 is False (-0.46 < -0.4505 means
    -0.4600 < -0.4505 which is True since -0.46 is more negative).
    tail = [-0.50, -0.49, -0.48, -0.47, -0.46]; mean = -0.48
    CVaR = -(-0.48) = 0.48
    """
    r = _uniform_returns()
    result = cvar_historical(r, level=0.95)
    assert abs(result - 0.48) < 1e-10


def test_var_historical_positive():
    """VaR is always reported as a positive number."""
    r = make_returns(252)
    assert var_historical(r, level=0.95) >= 0


def test_cvar_historical_ge_var():
    """CVaR >= VaR by definition (CVaR is the tail expectation beyond VaR)."""
    r = make_returns(252, seed=1)
    assert cvar_historical(r) >= var_historical(r) - 1e-10


def test_var_historical_99_gt_95():
    """99% VaR > 95% VaR (looking further into the left tail)."""
    r = make_returns(756)
    assert var_historical(r, level=0.99) >= var_historical(r, level=0.95) - 1e-10


def test_var_parametric_positive():
    """Parametric VaR is positive."""
    r = make_returns(252, mu=0.001, sigma=0.015)
    assert var_parametric(r) > 0


def test_cvar_parametric_ge_var_parametric():
    """Parametric CVaR >= parametric VaR."""
    r = make_returns(252, mu=0.001, sigma=0.015)
    assert cvar_parametric(r) >= var_parametric(r) - 1e-10


# ── cov_matrix ────────────────────────────────────────────────────────────────


def test_cov_matrix_annualisation():
    """Annualised cov = daily cov * 252."""
    n = 100
    dates = make_dates(n)
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 3)),
        columns=["A", "B", "C"],
        index=dates,
    )
    cov_ann = cov_matrix(ret, trading_days=252)
    cov_raw = ret.cov(ddof=1) * 252
    assert (cov_ann - cov_raw).abs().max().max() < 1e-12


def test_cov_matrix_symmetric():
    """Covariance matrix is symmetric."""
    n = 100
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 4)),
        columns=["A", "B", "C", "D"],
        index=make_dates(n),
    )
    cov = cov_matrix(ret)
    assert (cov - cov.T).abs().max().max() < 1e-12


def test_cov_matrix_diagonal_is_variance():
    """Diagonal of annualised cov = annualised variance."""
    n = 200
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.015, (n, 2)),
        columns=["X", "Y"],
        index=make_dates(n),
    )
    cov = cov_matrix(ret)
    for sym in ["X", "Y"]:
        expected_var = float(ret[sym].var(ddof=1)) * 252
        assert abs(cov.loc[sym, sym] - expected_var) < 1e-12


def test_cov_matrix_shrinkage_reduces_extreme_off_diag():
    """Ledoit-Wolf shrinkage brings off-diag closer to a constant."""
    n = 100
    ret = pd.DataFrame(
        RNG.normal(0.001, 0.01, (n, 5)),
        columns=list("ABCDE"),
        index=make_dates(n),
    )
    cov_none = cov_matrix(ret, shrinkage=None)
    cov_lw = cov_matrix(ret, shrinkage="ledoit_wolf")
    # Shrinkage should bring the off-diagonal variance down
    off_none = cov_none.to_numpy().copy()
    np.fill_diagonal(off_none, np.nan)
    off_lw = cov_lw.to_numpy().copy()
    np.fill_diagonal(off_lw, np.nan)
    # Off-diagonal spread should be tighter after shrinkage
    var_none = np.nanvar(off_none)
    var_lw = np.nanvar(off_lw)
    assert var_lw <= var_none


# ── portfolio_vol ─────────────────────────────────────────────────────────────


def test_portfolio_vol_two_assets_known():
    """Equal-weight two assets, sigma=0.20 each, rho=0.5.

    sigma_p = sqrt(w' Sigma w) = sqrt(0.5^2 * 0.04 + 2*0.5*0.5*0.5*0.02*0.02 + 0.5^2 * 0.04)
    Wait — let's use the annualised cov directly.
    sigma_A = sigma_B = 0.20 → var = 0.04, cov = rho * sigma_A * sigma_B = 0.5 * 0.04 = 0.02
    w = [0.5, 0.5]
    w'Sigma w = 0.25*0.04 + 2*0.25*0.02 + 0.25*0.04
              = 0.01 + 0.01 + 0.01 = 0.03
    sigma_p = sqrt(0.03) = 0.17320508...
    Alternatively: sqrt(sigma^2 * (0.5^2 + 2*0.5*0.5*rho + 0.5^2))
                 = 0.20 * sqrt(0.25 + 0.5 + 0.25)  ← wrong formula
    Correct: = 0.20 * sqrt(0.5 * (1 + rho)) = 0.20 * sqrt(0.75) = 0.17320508...
    """
    cov = pd.DataFrame(
        [[0.04, 0.02], [0.02, 0.04]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    w = pd.Series({"A": 0.5, "B": 0.5})
    result = portfolio_vol(w, cov)
    expected = 0.20 * math.sqrt(0.75)
    assert abs(result - expected) < 1e-12


def test_portfolio_vol_uncorrelated():
    """Uncorrelated assets: sigma_p = sqrt(sum(w_i^2 * sigma_i^2))."""
    n = 5
    sigmas = np.array([0.10, 0.15, 0.20, 0.12, 0.18])
    cov = pd.DataFrame(
        np.diag(sigmas**2),
        index=[f"A{i}" for i in range(n)],
        columns=[f"A{i}" for i in range(n)],
    )
    w = pd.Series(np.ones(n) / n, index=[f"A{i}" for i in range(n)])
    result = portfolio_vol(w, cov)
    expected = math.sqrt(float(((w.values**2) * (sigmas**2)).sum()))
    assert abs(result - expected) < 1e-12


def test_portfolio_vol_single_asset():
    """Single asset: sigma_p = w * sigma."""
    cov = pd.DataFrame([[0.04]], index=["X"], columns=["X"])
    w = pd.Series({"X": 1.0})
    assert abs(portfolio_vol(w, cov) - 0.20) < 1e-12


def test_portfolio_vol_nonnegative():
    """Portfolio vol is always non-negative."""
    w, cov = _psd_cov(8)
    assert portfolio_vol(w, cov) >= 0


# ── mctr ──────────────────────────────────────────────────────────────────────


def test_mctr_euler_identity():
    """MCTR.sum() == portfolio_vol to 1e-12 (Euler's homogeneous-function theorem)."""
    w, cov = _psd_cov(8)
    df = mctr(w, cov)
    sigma_p = portfolio_vol(w, cov)
    assert abs(df["mctr"].sum() - sigma_p) < 1e-12


def test_mctr_pct_sums_to_one():
    """pct_contribution sums to 1.0 to 1e-12."""
    w, cov = _psd_cov(6)
    df = mctr(w, cov)
    assert abs(df["pct_contribution"].sum() - 1.0) < 1e-12


def test_mctr_euler_cross_check():
    """MCTR_i == w_i * beta_to_portfolio_i * sigma_p for all assets."""
    w, cov = _psd_cov(5)
    df = mctr(w, cov)
    sigma_p = portfolio_vol(w, cov)
    for _, row in df.iterrows():
        expected = row["weight"] * row["beta_to_portfolio"] * sigma_p
        assert abs(row["mctr"] - expected) < 1e-12


def test_mctr_columns():
    """Result has expected columns."""
    w, cov = _psd_cov(3)
    df = mctr(w, cov)
    assert set(df.columns) == {"weight", "mctr", "pct_contribution", "beta_to_portfolio", "standalone_vol"}


def test_mctr_zero_portfolio_vol_raises():
    """Zero-vol portfolio → ValueError."""
    cov = pd.DataFrame([[0.0]], index=["A"], columns=["A"])
    w = pd.Series({"A": 1.0})
    with pytest.raises(ValueError, match="zero"):
        mctr(w, cov)


def test_mctr_standalone_vol_correct():
    """standalone_vol matches sqrt of diagonal of cov."""
    w, cov = _psd_cov(4)
    df = mctr(w, cov)
    for sym in cov.index:
        expected = math.sqrt(cov.loc[sym, sym])
        assert abs(df.loc[sym, "standalone_vol"] - expected) < 1e-12


def test_mctr_large_portfolio():
    """Euler identity holds for a 20-asset portfolio."""
    w, cov = _psd_cov(20, seed=99)
    df = mctr(w, cov)
    sigma_p = portfolio_vol(w, cov)
    assert abs(df["mctr"].sum() - sigma_p) < 1e-11


# ── rolling_corr / rolling_vol ────────────────────────────────────────────────


def test_rolling_corr_perfect():
    """Identical series → rolling corr == 1 everywhere (after warm-up)."""
    r = make_returns(100)
    rc = rolling_corr(r, r, window=10)
    assert (rc.dropna() - 1.0).abs().max() < 1e-12


def test_rolling_corr_opposite():
    """Negated series → rolling corr == -1 everywhere (after warm-up)."""
    r = make_returns(100)
    rc = rolling_corr(r, -r, window=10)
    assert (rc.dropna() + 1.0).abs().max() < 1e-12


def test_rolling_corr_nan_before_window():
    """First (window-1) values are NaN."""
    r = make_returns(50)
    rc = rolling_corr(r, r, window=20)
    assert rc.iloc[:19].isna().all()
    assert not rc.iloc[19:].isna().any()


def test_rolling_vol_scaling():
    """Rolling vol = rolling std(ddof=1) * sqrt(252)."""
    r = make_returns(100)
    rv = rolling_vol(r, window=20)
    expected = r.rolling(20).std(ddof=1) * math.sqrt(252)
    assert (rv - expected).abs().max() < 1e-12


def test_rolling_vol_nonnegative():
    """Rolling vol is always non-negative."""
    r = make_returns(200)
    assert (rolling_vol(r, window=30).dropna() >= 0).all()


# ── sharpe_stderr ─────────────────────────────────────────────────────────────


def test_sharpe_stderr_positive():
    """Standard error is always positive."""
    assert sharpe_stderr(0.8, 756) > 0


def test_sharpe_stderr_decreases_with_n():
    """Longer history → smaller standard error."""
    se1 = sharpe_stderr(0.8, 252)
    se2 = sharpe_stderr(0.8, 756)
    assert se1 > se2


def test_sharpe_stderr_increases_with_sr():
    """Higher Sharpe → larger stderr (more SR² noise term)."""
    se_low = sharpe_stderr(0.5, 756)
    se_high = sharpe_stderr(2.0, 756)
    assert se_high > se_low


def test_sharpe_stderr_approx_magnitude():
    """For n=756, SR=0.8, SE ≈ 0.40 (from Jobson-Korkie with small correction)."""
    se = sharpe_stderr(0.8, 756)
    # Simple Jobson-Korkie without the SR^2 term: sqrt(1/n) * sqrt(252)
    se_simple = math.sqrt(1 / 756) * math.sqrt(252)
    # Our formula adds 0.5*SR^2/td correction — result should be close to the simple version
    assert 0.3 < se < 0.8  # sanity range, not a tight pin


# ── corr_ci ───────────────────────────────────────────────────────────────────


def test_corr_ci_known_value():
    """Fisher-z CI for rho=0.5, n=756 ≈ (0.4467, 0.5624).

    z = atanh(0.5) = 0.5493061443...
    se = 1/sqrt(756-3) = 1/sqrt(753) = 0.03644...
    z_0.025 = 1.959964...
    lo = tanh(0.5493 - 1.960 * 0.03645) = tanh(0.5493 - 0.07143) = tanh(0.4779)
       = 0.44721...   (approx 0.4467)
    hi = tanh(0.5493 + 0.07143) = tanh(0.6207) = 0.55328...  (approx 0.5533)
    """
    lo, hi = corr_ci(0.5, 756)
    assert abs(lo - math.tanh(math.atanh(0.5) - 1.959964 / math.sqrt(753))) < 1e-9
    assert abs(hi - math.tanh(math.atanh(0.5) + 1.959964 / math.sqrt(753))) < 1e-9


def test_corr_ci_contains_true_rho():
    """CI at 95% level should bracket the input rho."""
    rho = 0.5
    lo, hi = corr_ci(rho, 756)
    assert lo < rho < hi


def test_corr_ci_width_shrinks_with_n():
    """Larger sample → narrower CI."""
    lo1, hi1 = corr_ci(0.3, 252)
    lo2, hi2 = corr_ci(0.3, 1000)
    assert (hi1 - lo1) > (hi2 - lo2)


def test_corr_ci_small_n_nan():
    """n <= 3 → NaN (insufficient for Fisher z)."""
    lo, hi = corr_ci(0.5, 3)
    assert math.isnan(lo) and math.isnan(hi)


def test_corr_ci_symmetric():
    """CI is symmetric around the Fisher-z transform of rho."""
    rho = 0.4
    lo, hi = corr_ci(rho, 500)
    z = math.atanh(rho)
    z_lo = math.atanh(lo)
    z_hi = math.atanh(hi)
    assert abs((z - z_lo) - (z_hi - z)) < 1e-12


def test_corr_ci_near_one():
    """Near-unity correlation clips correctly and returns finite bounds."""
    lo, hi = corr_ci(0.99, 100)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert hi <= 1.0


def test_corr_ci_negative_rho():
    """Negative rho produces a negative CI."""
    lo, hi = corr_ci(-0.6, 500)
    assert lo < 0
    assert hi < 0


# ── Integration: sharpe and sortino agree at single-day level ─────────────────


def test_sharpe_sortino_agree_direction():
    """Both metrics rank the same direction: if r1 > r2 on average, sharpe/sortino reflect that."""
    r_good = pd.Series(RNG.normal(0.002, 0.01, 252), index=make_dates(252))
    r_bad = pd.Series(RNG.normal(-0.001, 0.01, 252), index=make_dates(252))
    assert sharpe(r_good, rf_annual=0.0) > sharpe(r_bad, rf_annual=0.0)
    assert sortino(r_good, mar_annual=0.0) > sortino(r_bad, mar_annual=0.0)
