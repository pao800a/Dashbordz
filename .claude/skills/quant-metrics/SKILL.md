# Quant Metrics Reference Skill

**When to load:** Before implementing or reviewing any function in `src/analytics/`.  
**Purpose:** Pin every formula, input shape, and edge-case convention so they cannot
drift across sessions or subagents.

---

## 0. Golden rule — returns, never prices

Every analytics function in this project takes **simple daily return series** as input,
never price levels.  Violations are caught by `tests/test_readonly_guard.py`'s import-rule
test.

```python
r_t = (P_t - P_{t-1}) / P_{t-1}     # simple return  ← canonical
r_t = log(P_t / P_{t-1})             # log return — NOT used here
```

`to_returns(prices)` is the single function that converts prices → returns; everything
downstream assumes the input is already a return series.

**Why simple, not log?**  
Portfolio returns are a weighted sum: `r_p = Σ wᵢ rᵢ`.  This identity holds for simple
returns but not for log returns.  Log returns are used only inside annualisation helpers
where geometric compounding is needed.

---

## 1. Canonical data shapes

| Name | Type | Index | Columns | Values |
|---|---|---|---|---|
| `PriceFrame` | `pd.DataFrame` | `DatetimeIndex("date")`, tz-naive, normalised midnight, sorted, unique | symbols | adjusted close, float64 |
| `ReturnFrame` | `pd.DataFrame` | same | symbols | simple daily returns, float64, **zero NaNs after `align_returns`** |
| `Weights` | `pd.Series` | symbols | — | float64, `name="weight"`, **sums exactly to 1.0** |

`trading_days` default is **252** throughout.  Change via `settings.trading_days`.

---

## 2. Risk-free rate

```
daily_rf = (1 + rf_annual) ** (1 / trading_days) - 1
```

**Geometric de-annualisation**, not `rf_annual / 252`.  The difference is small but
non-zero and is tested to machine precision.  Every function that needs a daily rf
calls `daily_rf(rf_annual, trading_days)`.

---

## 3. Annualised return and volatility

```
ann_return_geo  = (1 + r).prod() ** (trading_days / n) - 1
ann_return_arith = r.mean() * trading_days
ann_vol         = r.std(ddof=1) * sqrt(trading_days)
```

Default is **geometric** return, **sqrt-scaling** for vol.  `ddof=1` throughout.

---

## 4. Sharpe ratio

```
excess = r - daily_rf(rf_annual)
sharpe = excess.mean() / excess.std(ddof=1) * sqrt(trading_days)
```

Edge cases:
- `std == 0` (constant returns) → return `NaN`, **not** `inf`.
- `rf` units: always an **annual decimal** passed in; the function converts to daily.
  Mixing an annual rf with daily returns is the classic bug — the signature enforces
  the annual form to make the conversion visible.

**Shift property (tested):** `sharpe(r + daily_rf(rf), rf) == sharpe(r, 0)` to 1e-12.

---

## 5. Sortino ratio

```
daily_mar = (1 + mar_annual) ** (1 / trading_days) - 1
d         = r - daily_mar
shortfall = np.minimum(d, 0.0)

# FULL denominator (Sortino's original, project default):
dd_full = sqrt( (shortfall ** 2).sum() / len(d) )

# DOWNSIDE_ONLY denominator (practitioner alternative, available as toggle):
dd_down = sqrt( (shortfall ** 2).sum() / (shortfall < 0).sum() )

sortino = d.mean() / dd * sqrt(trading_days)
```

Edge cases:
- All returns above MAR → `dd == 0` → return `inf` if `d.mean() > 0`, else `NaN`.
  This is documented and tested (not a bug).
- `SortinoDenom.FULL` is the default; results from the two conventions differ materially
  and **both variants must be pinned by tests** so the convention cannot drift silently.

---

## 6. Max drawdown

```python
cum = (1 + r).cumprod()               # price-normalised to 1
running_max = cum.cummax()
drawdown = cum / running_max - 1      # in (-1, 0]
max_dd = drawdown.min()               # negative number
peak = cum.idxmax()                   # date of the high-water mark BEFORE trough
trough = drawdown.idxmin()
# recovery: first date after trough where cum >= running_max at trough date
```

Returns `DrawdownStats` dataclass with `max_drawdown` (negative float), `peak`, `trough`,
`recovery` (or `None` if not recovered yet), `drawdown_days`, `recovery_days`.

---

## 7. VaR and CVaR — historical (empirical) method

**Method chosen:** historical / empirical.  All UI labels say "historical".

```python
# Both are reported as POSITIVE losses (i.e. multiplied by -1)
VaR_95  = -np.quantile(r, 1 - 0.95)           # = -np.quantile(r, 0.05)
CVaR_95 = -r[r <= np.quantile(r, 0.05)].mean()
```

`np.quantile` default interpolation is **"linear"** — pinned in tests (using
`method="lower"` would give a slightly different number).

Parametric variants (`var_parametric`, `cvar_parametric`) also exist for comparison
but are not the default; the UI labels which method is shown.

---

## 8. MCTR — Marginal Contribution to Risk

```
σ_p   = sqrt(w' Σ w)             # annualised portfolio vol (cov is annualised)
MCR_i = (Σ w)_i / σ_p            # marginal contribution to risk per unit weight
MCTR_i = w_i · MCR_i             # absolute contribution

# Euler's theorem: MCTR.sum() == σ_p  (tested to 1e-12)
pct_i = MCTR_i / σ_p             # fractional contribution; sums to 1
β_p_i = MCR_i / σ_p              # beta of asset i to the portfolio
       = (Σ w)_i / σ_p²          # equivalent formula
# Cross-check: MCTR_i == w_i · β_p_i · σ_p
```

The Euler identity `MCTR.sum() == σ_p` is the primary unit-test assertion.

---

## 9. Beta and correlation

```
beta(a, p) = Cov(a, p, ddof=1) / Var(p, ddof=1)
           = OLS slope of a on p (without intercept, with intercept — same result)
corr(a, b) = pearsonr(a, b)      # from scipy or pandas; also computed Spearman
```

Both must agree with the OLS slope from `statsmodels` to 1e-12 (triple-agreement test).

---

## 10. Jensen's alpha vs portfolio-relative alpha

**Two distinct quantities; never conflate them.**

```
# Jensen's alpha (textbook CAPM) — candidate vs BENCHMARK:
(r_c - rf_d) = α_J + β_J · (r_bench - rf_d) + ε
  α_J_annual = α_J_daily * 252  (arithmetic annualisation)

# Portfolio-relative alpha — candidate vs PORTFOLIO:
(r_c - rf_d) = α_P + β_P · (r_p - rf_d) + ε
  α_P_annual = α_P_daily * 252
```

**Both use `sm.add_constant`** (an explicit intercept).  Missing the intercept gives
wrong alpha even when the true alpha is zero (tested).

The *portfolio-relative* alpha is the decision-relevant quantity for the question
"does this candidate improve my portfolio?":

> Adding a candidate raises the portfolio's attainable Sharpe ratio iff α_P > 0.
> Max attainable Sharpe² = SR_p² + AR²  where AR = α_P_annual / σ_ε_annual

`alpha_ci`, `t_alpha`, `p_alpha` are always shown alongside alpha.
**Never display alpha without its confidence interval.**

---

## 11. Downside / crash beta

```
# Subset: days where portfolio return <= portfolio.quantile(0.10)
# Demeaning convention: SUBSET means (not full-sample means)
mask = portfolio_r <= portfolio_r.quantile(quantile)
a_sub = a[mask] - a[mask].mean()
p_sub = p[mask] - p[mask].mean()
beta_down = (a_sub * p_sub).sum() / (p_sub ** 2).sum()
```

Demeaning convention is **subset** (not full-sample), always recorded in
`DownsideBetaResult.demeaning = "subset"`.

**Lead with non-parametric numbers (more robust at ~76 obs):**
- `mean_candidate_on_bad_days` — average candidate return on portfolio's worst-decile days
- `capture_ratio = mean_candidate / mean_portfolio` on those days
- `co_negative_rate = P(r_c < 0 | bad day)`

Report `beta_down` as a secondary, always with `n_days` and a CI.

---

## 12. Short history / recent IPO handling

`align_returns` uses this algorithm (NOT a naive inner join):

1. Compute per-column `coverage = n_non_nan / n_union_sessions`.
2. Drop columns below `min_coverage` (default 0.60) **except** `protect` (always the
   candidate and benchmark).
3. Inner-join (`.dropna(how="any")`) the survivors → `n_effective`.
4. Warn below `min_obs` (252); grey out Sharpe/Sortino/alpha below `warn_obs` (126).
5. Report `binding_symbol` = the survivor whose short history set the start date.

**Never silently shorten the study window.** All truncation is reported in
`AlignmentReport` and surfaced in the Diagnostics tab.

---

## 13. Numerical edge cases

| Situation | Correct behaviour |
|---|---|
| `std(r) == 0` in Sharpe | Return `NaN`, not `inf` |
| All returns above MAR in Sortino | `dd == 0`; return `inf` if mean > 0, `NaN` otherwise |
| Fewer than `min_obs` observations | Show the number; do not suppress the metric |
| Fewer than `warn_obs` observations | Grey out Sharpe/Sortino/alpha in the UI |
| Zero-variance portfolio in MCTR | Raise `ValueError` — caller must check `w` is valid |
| Weights do not sum to 1 | `AssertionError` — enforce the invariant, do not silently normalise |
| `n_effective < 10 * n_assets` in cov | Warn and recommend `shrinkage="ledoit_wolf"` |

---

## 14. Fixed-weight look-ahead bias — required disclosure

`portfolio_return_series(returns, weights, mode=FIXED)` computes:

```
r_p,t = Σᵢ wᵢ · rᵢ,t    using TODAY'S weights for ALL historical dates
```

This is the standard approach for risk decomposition but it **introduces look-ahead bias**
in return levels: today's weights are large in assets that already went up.  Therefore:

- The **before** portfolio return and Sharpe shown in the dashboard are biased **upward**
  and must be labelled *"synthetic, fixed current weights — not realised performance"*.
- The **risk** metrics (vol, correlations, betas, MCTR) are approximately unbiased.
- The **before/after deltas** in the what-if panel are the trustworthy output.

Always show the `DRIFT` (buy-and-hold) series alongside `FIXED` so the user can see the
size of the bias.
