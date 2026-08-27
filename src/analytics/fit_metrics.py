"""
Portfolio-fit metrics: regressions, betas, correlations, downside analysis, overlap.

All inputs are **daily simple return series** (not prices).  See the quant-metrics
skill for formulas, conventions and edge-case documentation.

Key distinction between the two alpha variants:
  - ``jensens_alpha`` — candidate vs market benchmark (textbook CAPM).
  - ``portfolio_relative_alpha`` — candidate vs the portfolio (decision-relevant).
    Adding a candidate raises the portfolio's attainable Sharpe iff
    ``portfolio_relative_alpha > 0``; the headline figure is
    ``appraisal_ratio = alpha_annual / resid_vol_annual``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analytics.returns import daily_rf


# ── Result dataclasses ────────────────────────────────────────────────────────


@dataclass
class RegressionResult:
    """Full OLS regression output.

    All return quantities are in **daily** units unless the suffix ``_annual``
    is present.  Annualisation: ``alpha_annual = alpha_daily * 252`` (arithmetic).
    """

    alpha_daily: float
    """Intercept in daily return units."""

    alpha_annual: float
    """alpha_daily * 252.  NOT a compounded return — arithmetic annualisation."""

    beta: float
    """Slope coefficient."""

    se_alpha: float
    """Standard error of the intercept."""

    se_beta: float
    """Standard error of the slope."""

    t_alpha: float
    """t-statistic for the intercept (alpha_daily / se_alpha)."""

    t_beta: float
    """t-statistic for the slope."""

    p_alpha: float
    """Two-sided p-value for alpha."""

    p_beta: float
    """Two-sided p-value for beta."""

    r_squared: float
    """Coefficient of determination."""

    adj_r_squared: float
    """Adjusted R²."""

    resid_vol_daily: float
    """Standard deviation of residuals (daily, ddof=2 for intercept + slope)."""

    resid_vol_annual: float
    """resid_vol_daily * sqrt(252)."""

    alpha_ci: tuple[float, float]
    """95 % CI for alpha_daily."""

    beta_ci: tuple[float, float]
    """95 % CI for beta."""

    appraisal_ratio: float
    """alpha_annual / resid_vol_annual.  The primary fit-quality number."""

    cov_type: str
    """Covariance type used: ``"nonrobust"`` or ``"HAC"``."""

    n_obs: int
    """Number of daily observations used."""

    excess_of_rf: bool
    """True if the regression ran on excess returns (r - rf)."""


@dataclass
class CorrelationResult:
    """Pearson and Spearman correlation with a Fisher-z confidence interval."""

    pearson: float
    spearman: float
    n_obs: int
    ci_low: float
    ci_high: float
    alpha: float = 0.05


@dataclass
class DownsideBetaResult:
    """Downside (and upside) beta analysis.

    Leads with directly interpretable numbers; beta is secondary.
    """

    beta_down: float
    """OLS beta on the bottom-``quantile`` subset of portfolio returns."""

    beta_up: float
    """OLS beta on the top-``quantile`` subset."""

    asymmetry: float
    """beta_down - beta_up.  Positive = worse diversifier in crashes."""

    mean_candidate_on_bad_days: float
    """Average candidate return on the portfolio's worst days."""

    mean_portfolio_on_bad_days: float
    """Average portfolio return on those same days."""

    capture_ratio: float
    """mean_candidate_on_bad_days / mean_portfolio_on_bad_days.
    1.0 = moves in lockstep; <1 = partial hedge; >1 = amplifies losses."""

    co_negative_rate: float
    """Fraction of bad-portfolio days where the candidate was also negative."""

    n_days: int
    """Number of observations in the downside subset."""

    quantile: float
    """Quantile threshold used (e.g. 0.10)."""

    demeaning: str
    """Convention used for OLS demeaning: always ``"subset"`` in this project."""

    beta_down_ci: tuple[float, float]
    """95 % CI for beta_down."""


@dataclass
class OverlapResult:
    """Sector and asset-class overlap between candidate and holdings."""

    weight_same_industry: float
    weight_same_category: float
    weight_same_asset_class: float
    weight_unknown: float
    overlap_table: pd.DataFrame
    """columns: [symbol, weight, industry, category, asset_class, overlap_industry,
    overlap_category, overlap_asset_class]"""
    herfindahl_before: float
    """Sum of squared sector weights before adding candidate."""
    herfindahl_after: float
    """Sum of squared sector weights after adding candidate at smallest test weight."""
    confidence: str
    """``"high"`` or ``"low"``."""
    confidence_reason: str


@dataclass
class DrawdownOverlapResult:
    """How much the candidate is underwater when the portfolio is."""

    jaccard: float
    """Jaccard similarity between ``(portfolio uw < -threshold)`` and
    ``(candidate uw < -threshold)`` boolean masks."""

    conditional_rate: float
    """P(candidate underwater | portfolio underwater)."""

    corr_in_drawdown: float
    """Pearson correlation during portfolio drawdown periods."""

    episodes: pd.DataFrame
    """Per-portfolio-episode table."""

    candidate_worst: pd.DataFrame
    """Top-5 candidate drawdown episodes with portfolio return over the window."""


@dataclass
class FitReport:
    """Aggregated fit report for the dashboard."""

    symbol: str
    n_obs: int
    jensens: RegressionResult
    portfolio_alpha: RegressionResult
    max_attainable_sharpe: float
    correlation: CorrelationResult
    correlation_vs_holdings: pd.DataFrame
    downside_beta: DownsideBetaResult
    overlap: OverlapResult | None
    drawdown_overlap: DrawdownOverlapResult

    def to_frame(self) -> pd.DataFrame:
        """Flat representation for the dashboard table."""
        rows: list[dict] = [
            # Correlation
            {"metric": "Correlation (Pearson)", "value": self.correlation.pearson,
             "unit": "ratio", "ci_low": self.correlation.ci_low,
             "ci_high": self.correlation.ci_high, "n_obs": self.n_obs},
            {"metric": "Correlation (Spearman)", "value": self.correlation.spearman,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"),
             "n_obs": self.n_obs},
            # Portfolio-relative alpha
            {"metric": "Portfolio-relative alpha (annual)", "value": self.portfolio_alpha.alpha_annual,
             "unit": "pct", "ci_low": self.portfolio_alpha.alpha_ci[0] * 252,
             "ci_high": self.portfolio_alpha.alpha_ci[1] * 252, "n_obs": self.n_obs},
            {"metric": "t(alpha vs portfolio)", "value": self.portfolio_alpha.t_alpha,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"), "n_obs": self.n_obs},
            {"metric": "Beta vs portfolio", "value": self.portfolio_alpha.beta,
             "unit": "ratio", "ci_low": self.portfolio_alpha.beta_ci[0],
             "ci_high": self.portfolio_alpha.beta_ci[1], "n_obs": self.n_obs},
            {"metric": "Appraisal ratio", "value": self.portfolio_alpha.appraisal_ratio,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"), "n_obs": self.n_obs},
            {"metric": "Max attainable Sharpe", "value": self.max_attainable_sharpe,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"), "n_obs": self.n_obs},
            # Jensen's alpha
            {"metric": "Jensen's alpha (annual, vs benchmark)", "value": self.jensens.alpha_annual,
             "unit": "pct", "ci_low": self.jensens.alpha_ci[0] * 252,
             "ci_high": self.jensens.alpha_ci[1] * 252, "n_obs": self.n_obs},
            {"metric": "Beta vs benchmark", "value": self.jensens.beta,
             "unit": "ratio", "ci_low": self.jensens.beta_ci[0],
             "ci_high": self.jensens.beta_ci[1], "n_obs": self.n_obs},
            # Downside
            {"metric": "Downside beta", "value": self.downside_beta.beta_down,
             "unit": "ratio", "ci_low": self.downside_beta.beta_down_ci[0],
             "ci_high": self.downside_beta.beta_down_ci[1], "n_obs": self.downside_beta.n_days},
            {"metric": "Upside beta", "value": self.downside_beta.beta_up,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"),
             "n_obs": self.downside_beta.n_days},
            {"metric": "Asymmetry (down - up beta)", "value": self.downside_beta.asymmetry,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"),
             "n_obs": self.downside_beta.n_days},
            {"metric": "Co-negative rate", "value": self.downside_beta.co_negative_rate,
             "unit": "pct", "ci_low": float("nan"), "ci_high": float("nan"),
             "n_obs": self.downside_beta.n_days},
            # Drawdown overlap
            {"metric": "Drawdown overlap (Jaccard)", "value": self.drawdown_overlap.jaccard,
             "unit": "ratio", "ci_low": float("nan"), "ci_high": float("nan"), "n_obs": self.n_obs},
            {"metric": "Conditional drawdown rate", "value": self.drawdown_overlap.conditional_rate,
             "unit": "pct", "ci_low": float("nan"), "ci_high": float("nan"), "n_obs": self.n_obs},
        ]
        return pd.DataFrame(rows)


# ── Regression helpers ────────────────────────────────────────────────────────


def ols_regression(
    y: pd.Series,
    x: pd.Series,
    *,
    rf_annual: float = 0.0,
    hac_lags: int | None = None,
) -> RegressionResult:
    """Ordinary-least-squares regression of y on x with an intercept.

    Optionally subtracts daily rf from both series before fitting.

    Args:
        y: Dependent variable (candidate daily returns).
        x: Independent variable (benchmark or portfolio daily returns).
        rf_annual: Annual risk-free rate; subtracted from both series if > 0.
        hac_lags: If set, use Newey-West HAC standard errors with this lag count.
            Recommended: ``int(4 * (n/100)**(2/9))``.

    Returns:
        :class:`RegressionResult` with all statistics.
    """
    # Align
    df = pd.concat([y, x], axis=1).dropna()
    df.columns = ["y", "x"]
    n = len(df)

    if rf_annual > 0:
        rf_d = daily_rf(rf_annual)
        df["y"] = df["y"] - rf_d
        df["x"] = df["x"] - rf_d
        excess = True
    else:
        excess = False

    X = sm.add_constant(df["x"].to_numpy())
    Y = df["y"].to_numpy()

    model = sm.OLS(Y, X).fit(
        cov_type="HAC" if hac_lags is not None else "nonrobust",
        cov_kwds={"maxlags": hac_lags} if hac_lags is not None else None,
    )

    alpha_daily = float(model.params[0])
    beta = float(model.params[1])
    se_alpha = float(model.bse[0])
    se_beta = float(model.bse[1])
    t_alpha = float(model.tvalues[0])
    t_beta = float(model.tvalues[1])
    p_alpha = float(model.pvalues[0])
    p_beta = float(model.pvalues[1])
    r2 = float(model.rsquared)
    adj_r2 = float(model.rsquared_adj)
    resid = model.resid
    resid_vol_daily = float(np.std(resid, ddof=2)) if n > 2 else float("nan")
    resid_vol_annual = resid_vol_daily * math.sqrt(252) if math.isfinite(resid_vol_daily) else float("nan")

    ci = model.conf_int(alpha=0.05)
    alpha_ci = (float(ci[0][0]), float(ci[1][0]))
    beta_ci = (float(ci[0][1]), float(ci[1][1]))

    alpha_annual = alpha_daily * 252
    if math.isfinite(resid_vol_annual) and resid_vol_annual > 0:
        appraisal = alpha_annual / resid_vol_annual
    else:
        appraisal = float("nan")

    cov_type = "HAC" if hac_lags is not None else "nonrobust"

    return RegressionResult(
        alpha_daily=alpha_daily,
        alpha_annual=alpha_annual,
        beta=beta,
        se_alpha=se_alpha,
        se_beta=se_beta,
        t_alpha=t_alpha,
        t_beta=t_beta,
        p_alpha=p_alpha,
        p_beta=p_beta,
        r_squared=r2,
        adj_r_squared=adj_r2,
        resid_vol_daily=resid_vol_daily,
        resid_vol_annual=resid_vol_annual,
        alpha_ci=alpha_ci,
        beta_ci=beta_ci,
        appraisal_ratio=appraisal,
        cov_type=cov_type,
        n_obs=n,
        excess_of_rf=excess,
    )


def jensens_alpha(
    candidate: pd.Series,
    benchmark: pd.Series,
    *,
    rf_annual: float = 0.04,
    hac_lags: int | None = None,
) -> RegressionResult:
    """Jensen's alpha: textbook CAPM regression vs a market benchmark.

    ``(r_c - rf) = alpha + beta * (r_bench - rf) + epsilon``

    This is NOT the decision-relevant metric for portfolio fit.  Use
    :func:`portfolio_relative_alpha` for that.

    Args:
        candidate: Candidate daily returns.
        benchmark: Benchmark daily returns (e.g. SPY).
        rf_annual: Annual risk-free rate.
        hac_lags: Newey-West HAC lags.

    Returns:
        :class:`RegressionResult`.
    """
    return ols_regression(candidate, benchmark, rf_annual=rf_annual, hac_lags=hac_lags)


def portfolio_relative_alpha(
    candidate: pd.Series,
    portfolio: pd.Series,
    *,
    rf_annual: float = 0.04,
    hac_lags: int | None = None,
) -> RegressionResult:
    """Portfolio-relative alpha: regress candidate on the portfolio.

    ``(r_c - rf) = alpha + beta * (r_p - rf) + epsilon``

    **Decision rule:** adding the candidate raises the portfolio's attainable
    Sharpe iff ``alpha > 0``.  The primary fit summary number is
    ``appraisal_ratio = alpha_annual / resid_vol_annual``.

    Args:
        candidate: Candidate daily returns.
        portfolio: Existing portfolio daily returns.
        rf_annual: Annual risk-free rate.
        hac_lags: Newey-West HAC lags.

    Returns:
        :class:`RegressionResult`.
    """
    return ols_regression(candidate, portfolio, rf_annual=rf_annual, hac_lags=hac_lags)


def max_attainable_sharpe(sharpe_portfolio: float, appraisal_ratio: float) -> float:
    """Maximum portfolio Sharpe achievable by adding the candidate.

    Treynor-Black theorem::

        SR_max = sqrt(SR_p^2 + AR^2)

    where ``AR = alpha_annual / resid_vol_annual``.

    Args:
        sharpe_portfolio: Annualised Sharpe of the current portfolio.
        appraisal_ratio: ``portfolio_relative_alpha.appraisal_ratio``.

    Returns:
        Maximum attainable annualised Sharpe.
    """
    return math.sqrt(sharpe_portfolio**2 + appraisal_ratio**2)


# ── Beta and correlation ──────────────────────────────────────────────────────


def beta(a: pd.Series, b: pd.Series) -> float:
    """Simple OLS beta of *a* on *b* (no intercept-vs-rf adjustment).

    Equivalent to ``Cov(a, b) / Var(b)`` (ddof=1).

    Args:
        a: Asset returns.
        b: Benchmark returns.

    Returns:
        Beta coefficient.
    """
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 2:
        return float("nan")
    cov = df.iloc[:, 0].cov(df.iloc[:, 1])
    var_b = df.iloc[:, 1].var(ddof=1)
    if var_b == 0.0:
        return float("nan")
    return float(cov / var_b)


def correlation(a: pd.Series, b: pd.Series, alpha: float = 0.05) -> CorrelationResult:
    """Pearson and Spearman correlation with a Fisher-z confidence interval.

    Args:
        a: First return series.
        b: Second return series.
        alpha: Significance level for the CI.  Default 0.05.

    Returns:
        :class:`CorrelationResult`.
    """
    from scipy import stats as sp_stats
    from src.analytics.risk_metrics import corr_ci

    df = pd.concat([a, b], axis=1).dropna()
    n = len(df)
    if n < 3:
        return CorrelationResult(
            pearson=float("nan"), spearman=float("nan"), n_obs=n,
            ci_low=float("nan"), ci_high=float("nan"), alpha=alpha,
        )

    rho_p = float(df.iloc[:, 0].corr(df.iloc[:, 1]))
    rho_s = float(sp_stats.spearmanr(df.iloc[:, 0], df.iloc[:, 1]).statistic)
    lo, hi = corr_ci(rho_p, n, alpha=alpha)

    return CorrelationResult(
        pearson=rho_p, spearman=rho_s, n_obs=n, ci_low=lo, ci_high=hi, alpha=alpha,
    )


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of a returns frame.

    Args:
        returns: NaN-free returns frame.

    Returns:
        Correlation matrix (same index and columns).
    """
    return returns.corr(method="pearson")


def candidate_vs_holdings(
    candidate: pd.Series,
    holdings: pd.DataFrame,
    weights: pd.Series,
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-holding correlation and beta of the candidate against each holding.

    Also computes ``contribution_to_corr = w_i * rho_i * sigma_i / sigma_p``
    where ``sigma_p`` is the portfolio vol implied by the holdings alone.

    Args:
        candidate: Candidate daily returns.
        holdings: NaN-free returns frame for each holding.
        weights: Portfolio weights aligned to holding columns.
        alpha: CI significance level.

    Returns:
        DataFrame, index = symbol, columns =
        ``[weight, corr, corr_ci_low, corr_ci_high, beta_cand_on_holding, n_obs,
        contribution_to_corr]``.
    """
    from src.analytics.risk_metrics import corr_ci as _corr_ci, cov_matrix

    w = weights.reindex(holdings.columns).fillna(0.0)

    # Annualised portfolio vol from holdings
    cov = cov_matrix(holdings)
    w_arr = w.to_numpy()
    c_arr = cov.to_numpy()
    var_p = float(w_arr @ c_arr @ w_arr)
    sigma_p = math.sqrt(max(var_p, 0.0))

    rows: list[dict[str, Any]] = []
    for sym in holdings.columns:
        h = holdings[sym]
        df = pd.concat([candidate, h], axis=1).dropna()
        n = len(df)
        rho = float(df.iloc[:, 0].corr(df.iloc[:, 1])) if n >= 2 else float("nan")
        sigma_i = float(h.std(ddof=1) * math.sqrt(252))
        lo, hi = _corr_ci(rho, n, alpha=alpha) if n >= 4 else (float("nan"), float("nan"))
        b = beta(candidate, h)
        wi = float(w.get(sym, 0.0))
        contrib = float(wi * rho * sigma_i / sigma_p) if sigma_p > 0 else float("nan")
        rows.append({
            "weight": wi,
            "corr": rho,
            "corr_ci_low": lo,
            "corr_ci_high": hi,
            "beta_cand_on_holding": b,
            "n_obs": n,
            "contribution_to_corr": contrib,
        })

    return pd.DataFrame(rows, index=pd.Index(holdings.columns, name="symbol"))


# ── Downside beta ─────────────────────────────────────────────────────────────


def downside_beta(
    candidate: pd.Series,
    portfolio: pd.Series,
    *,
    quantile: float = 0.10,
) -> DownsideBetaResult:
    """Downside (and upside) beta of candidate vs portfolio.

    The downside subset is the bottom-``quantile`` of *portfolio* returns.
    Demeaning convention: **subset means** (not full-sample).

    Returns:
        :class:`DownsideBetaResult`.
    """
    df = pd.concat([candidate, portfolio], axis=1).dropna()
    df.columns = ["c", "p"]

    threshold_down = float(df["p"].quantile(quantile))
    threshold_up = float(df["p"].quantile(1.0 - quantile))

    down_mask = df["p"] <= threshold_down
    up_mask = df["p"] >= threshold_up

    def _ols_beta_subset(sub: pd.DataFrame) -> tuple[float, tuple[float, float]]:
        n_sub = len(sub)
        if n_sub < 4:
            return float("nan"), (float("nan"), float("nan"))
        # Demean by subset means
        x = sub["p"].to_numpy()
        y = sub["c"].to_numpy()
        x_dm = x - x.mean()
        y_dm = y - y.mean()
        var_x = float(np.dot(x_dm, x_dm) / (n_sub - 1))
        if var_x == 0.0:
            return float("nan"), (float("nan"), float("nan"))
        b = float(np.dot(x_dm, y_dm) / (n_sub - 1) / var_x)
        # SE via full OLS on demeaned data (no intercept, df=n-1)
        resid = y_dm - b * x_dm
        se2 = float(np.dot(resid, resid) / (n_sub - 2)) if n_sub > 2 else float("nan")
        se_b = math.sqrt(se2 / ((n_sub - 1) * var_x)) if math.isfinite(se2) and se2 >= 0 else float("nan")
        from scipy.stats import t as t_dist
        t_crit = float(t_dist.ppf(0.975, df=n_sub - 2)) if n_sub > 2 else float("nan")
        ci = (b - t_crit * se_b, b + t_crit * se_b) if math.isfinite(se_b) else (float("nan"), float("nan"))
        return b, ci

    down_sub = df[down_mask]
    up_sub = df[up_mask]

    beta_down, ci_down = _ols_beta_subset(down_sub)
    beta_up, _ = _ols_beta_subset(up_sub)

    n_days = int(down_mask.sum())
    mean_c_bad = float(down_sub["c"].mean()) if n_days > 0 else float("nan")
    mean_p_bad = float(down_sub["p"].mean()) if n_days > 0 else float("nan")
    cap_ratio = float(mean_c_bad / mean_p_bad) if (n_days > 0 and mean_p_bad != 0) else float("nan")
    co_neg = float((down_sub["c"] < 0).mean()) if n_days > 0 else float("nan")
    asym = float(beta_down - beta_up) if (math.isfinite(beta_down) and math.isfinite(beta_up)) else float("nan")

    return DownsideBetaResult(
        beta_down=beta_down,
        beta_up=beta_up,
        asymmetry=asym,
        mean_candidate_on_bad_days=mean_c_bad,
        mean_portfolio_on_bad_days=mean_p_bad,
        capture_ratio=cap_ratio,
        co_negative_rate=co_neg,
        n_days=n_days,
        quantile=quantile,
        demeaning="subset",
        beta_down_ci=ci_down,
    )


# ── Overlap ───────────────────────────────────────────────────────────────────


def overlap_score(
    candidate_meta: dict[str, Any],
    holdings_meta: dict[str, dict[str, Any]],
    weights: pd.Series,
) -> OverlapResult:
    """Sector and asset-class overlap between candidate and holdings.

    Caveat: IBKR gives no look-through holdings for ETFs, so "sector overlap"
    is a label match on the fund itself — near-useless for broad ETFs.  Use
    ``candidate_vs_holdings`` contribution-to-corr as the real overlap measure.

    Args:
        candidate_meta: Dict with keys ``industry``, ``category``, ``asset_class``.
        holdings_meta: Dict of symbol → same dict structure.
        weights: Holdings weights indexed by symbol.

    Returns:
        :class:`OverlapResult`.
    """
    cand_industry = candidate_meta.get("industry", "Unknown")
    cand_category = candidate_meta.get("category", "Unknown")
    cand_asset_class = candidate_meta.get("asset_class", "OTHER")

    rows: list[dict[str, Any]] = []
    w_same_ind = 0.0
    w_same_cat = 0.0
    w_same_ac = 0.0
    w_unknown = 0.0

    for sym, meta in holdings_meta.items():
        w = float(weights.get(sym, 0.0))
        h_ind = meta.get("industry", "Unknown")
        h_cat = meta.get("category", "Unknown")
        h_ac = meta.get("asset_class", "OTHER")
        ov_ind = h_ind == cand_industry and cand_industry not in ("Unknown", "")
        ov_cat = h_cat == cand_category and cand_category not in ("Unknown", "")
        ov_ac = h_ac == cand_asset_class
        if h_ind in ("Unknown", "") or cand_industry in ("Unknown", ""):
            w_unknown += w
        if ov_ind:
            w_same_ind += w
        if ov_cat:
            w_same_cat += w
        if ov_ac:
            w_same_ac += w
        rows.append({
            "symbol": sym, "weight": w,
            "industry": h_ind, "category": h_cat, "asset_class": h_ac,
            "overlap_industry": ov_ind, "overlap_category": ov_cat, "overlap_asset_class": ov_ac,
        })

    table = pd.DataFrame(rows)

    # Herfindahl by asset class
    def _herfindahl(by_col: str, data: pd.DataFrame) -> float:
        if data.empty:
            return 0.0
        ac_weights = data.groupby(by_col)["weight"].sum()
        total = ac_weights.sum()
        if total == 0:
            return 0.0
        normalized = ac_weights / total
        return float((normalized**2).sum())

    hhi_before = _herfindahl("asset_class", table)
    # Approximate: add candidate at 5% test weight and renormalise
    test_row = pd.DataFrame([{
        "symbol": "CANDIDATE", "weight": 0.05,
        "industry": cand_industry, "category": cand_category, "asset_class": cand_asset_class,
        "overlap_industry": False, "overlap_category": False, "overlap_asset_class": False,
    }])
    table_after = pd.concat([table, test_row], ignore_index=True)
    hhi_after = _herfindahl("asset_class", table_after)

    n_holdings = len(holdings_meta)
    total_weight = float(weights.sum())
    confidence_low = w_unknown / max(total_weight, 1e-9) > 0.20 or \
                     candidate_meta.get("source", "unknown") != "ibkr"
    confidence = "low" if confidence_low else "high"
    reason = []
    if w_unknown / max(total_weight, 1e-9) > 0.20:
        reason.append(f">{w_unknown:.0%} portfolio weight has unknown sector")
    if candidate_meta.get("source", "unknown") != "ibkr":
        reason.append("candidate metadata from static lookup, not IBKR")
    confidence_reason = "; ".join(reason) if reason else "both candidate and holdings have IBKR metadata"

    return OverlapResult(
        weight_same_industry=w_same_ind,
        weight_same_category=w_same_cat,
        weight_same_asset_class=w_same_ac,
        weight_unknown=w_unknown,
        overlap_table=table,
        herfindahl_before=hhi_before,
        herfindahl_after=hhi_after,
        confidence=confidence,
        confidence_reason=confidence_reason,
    )


# ── Drawdown overlap ──────────────────────────────────────────────────────────


def drawdown_overlap(
    candidate: pd.Series,
    portfolio: pd.Series,
    *,
    threshold: float = 0.05,
    top_n: int = 5,
) -> DrawdownOverlapResult:
    """Quantify co-occurrence of drawdowns between candidate and portfolio.

    Args:
        candidate: Candidate daily returns.
        portfolio: Portfolio daily returns.
        threshold: Underwater depth that qualifies as a drawdown.
        top_n: Number of portfolio episodes to report in detail.

    Returns:
        :class:`DrawdownOverlapResult`.
    """
    from src.analytics.returns import underwater

    df = pd.concat([candidate, portfolio], axis=1).dropna()
    df.columns = ["c", "p"]

    uw_p = underwater(df["p"])
    uw_c = underwater(df["c"])

    mask_p = uw_p < -threshold
    mask_c = uw_c < -threshold

    # Jaccard
    both = (mask_p & mask_c).sum()
    either = (mask_p | mask_c).sum()
    jaccard = float(both / either) if either > 0 else 0.0

    # Conditional
    n_p_uw = int(mask_p.sum())
    conditional = float((mask_c & mask_p).sum() / n_p_uw) if n_p_uw > 0 else 0.0

    # Correlation during portfolio drawdown
    p_dd_returns = df["p"][mask_p]
    c_dd_returns = df["c"][mask_p]
    if len(p_dd_returns) > 2:
        corr_dd = float(p_dd_returns.corr(c_dd_returns))
    else:
        corr_dd = float("nan")

    # Per-episode table
    episodes: list[dict] = []
    in_dd = False
    ep_start = df.index[0]

    for date, val in uw_p.items():
        if val < -threshold:
            if not in_dd:
                in_dd = True
                ep_start = date
        else:
            if in_dd:
                ep = df.loc[ep_start:date]
                episodes.append({
                    "port_peak": ep_start,
                    "port_trough_date": uw_p.loc[ep_start:date].idxmin(),
                    "port_dd": float(uw_p.loc[ep_start:date].min()),
                    "candidate_return_over_episode": float((1 + ep["c"]).prod() - 1),
                    "candidate_max_dd_in_episode": float(underwater(ep["c"]).min()),
                    "candidate_depth_at_trough": float(
                        uw_c.get(uw_p.loc[ep_start:date].idxmin(), float("nan"))
                    ),
                })
                in_dd = False

    # Last unclosed episode
    if in_dd:
        ep = df.loc[ep_start:]
        episodes.append({
            "port_peak": ep_start,
            "port_trough_date": uw_p.loc[ep_start:].idxmin(),
            "port_dd": float(uw_p.loc[ep_start:].min()),
            "candidate_return_over_episode": float((1 + ep["c"]).prod() - 1),
            "candidate_max_dd_in_episode": float(underwater(ep["c"]).min()),
            "candidate_depth_at_trough": float(
                uw_c.get(uw_p.loc[ep_start:].idxmin(), float("nan"))
            ),
        })

    ep_df = pd.DataFrame(episodes).sort_values("port_dd").head(top_n) if episodes else pd.DataFrame()

    # Candidate's own worst episodes with portfolio return over the window
    uw_c_full = underwater(df["c"])
    c_episodes: list[dict] = []
    in_dd_c = False
    ep_start_c = df.index[0]

    for date, val in uw_c_full.items():
        if val < -threshold:
            if not in_dd_c:
                in_dd_c = True
                ep_start_c = date
        else:
            if in_dd_c:
                ep = df.loc[ep_start_c:date]
                c_episodes.append({
                    "cand_peak": ep_start_c,
                    "cand_dd": float(uw_c_full.loc[ep_start_c:date].min()),
                    "portfolio_return": float((1 + ep["p"]).prod() - 1),
                })
                in_dd_c = False

    cand_worst = (
        pd.DataFrame(c_episodes).sort_values("cand_dd").head(top_n)
        if c_episodes else pd.DataFrame()
    )

    return DrawdownOverlapResult(
        jaccard=jaccard,
        conditional_rate=conditional,
        corr_in_drawdown=corr_dd,
        episodes=ep_df,
        candidate_worst=cand_worst,
    )


# ── compute_fit_report ────────────────────────────────────────────────────────


def compute_fit_report(
    candidate: pd.Series,
    portfolio: pd.Series,
    benchmark: pd.Series,
    holdings: pd.DataFrame,
    weights: pd.Series,
    *,
    rf_annual: float = 0.04,
    candidate_meta: dict[str, Any] | None = None,
    holdings_meta: dict[str, dict[str, Any]] | None = None,
    downside_quantile: float = 0.10,
    hac_lags: int | None = None,
    sharpe_portfolio: float | None = None,
) -> FitReport:
    """Compute the full fit report for the dashboard.

    Args:
        candidate: Candidate daily returns.
        portfolio: Portfolio daily returns (FIXED-weight synthetic).
        benchmark: Benchmark daily returns (e.g. SPY).
        holdings: NaN-free returns frame for each holding.
        weights: Holdings weights.
        rf_annual: Annual risk-free rate.
        candidate_meta: Sector/class metadata for the candidate.
        holdings_meta: Per-holding metadata.
        downside_quantile: Bottom-quantile threshold for downside beta.
        hac_lags: Newey-West lag count.
        sharpe_portfolio: Pre-computed portfolio Sharpe (for max_attainable_sharpe).

    Returns:
        :class:`FitReport`.
    """
    reg_jensen = jensens_alpha(candidate, benchmark, rf_annual=rf_annual, hac_lags=hac_lags)
    reg_port = portfolio_relative_alpha(candidate, portfolio, rf_annual=rf_annual, hac_lags=hac_lags)
    corr_result = correlation(candidate, portfolio)
    cand_vs = candidate_vs_holdings(candidate, holdings, weights)
    db = downside_beta(candidate, portfolio, quantile=downside_quantile)
    dd_ov = drawdown_overlap(candidate, portfolio)

    # Overlap (optional, requires metadata)
    ov_result: OverlapResult | None = None
    if candidate_meta is not None and holdings_meta is not None:
        ov_result = overlap_score(candidate_meta, holdings_meta, weights)

    # Max attainable Sharpe
    if sharpe_portfolio is not None and math.isfinite(reg_port.appraisal_ratio):
        mas = max_attainable_sharpe(sharpe_portfolio, reg_port.appraisal_ratio)
    else:
        mas = float("nan")

    return FitReport(
        symbol=str(candidate.name),
        n_obs=reg_port.n_obs,
        jensens=reg_jensen,
        portfolio_alpha=reg_port,
        max_attainable_sharpe=mas,
        correlation=corr_result,
        correlation_vs_holdings=cand_vs,
        downside_beta=db,
        overlap=ov_result,
        drawdown_overlap=dd_ov,
    )
