# /add-metric

Scaffolds a new fit or risk metric following the project's established pattern.

## Usage

```
/add-metric <MetricName> "<one-line description>" [--module fit|risk|returns|simulator]
```

Examples:
- `/add-metric OmegaRatio "Ratio of gains to losses above a threshold return"`
- `/add-metric TreynorRatio "Excess return per unit of systematic risk (beta)" --module fit`

## What this command does

1. **Reads the quant-metrics skill** to understand the formula conventions.
2. **Reads the target module** (`src/analytics/fit_metrics.py` by default, or the module
   specified by `--module`) to understand the existing function and docstring pattern.
3. **Implements the function** in the appropriate module, following the same style:
   - Type hints on all parameters and return type
   - Docstring explaining the formula (LaTeX-style), the input shape
     ("daily return series, not prices"), and any edge cases
   - Returns a named dataclass or scalar consistent with existing functions
   - No imports from `src.ibkr`, `streamlit`, or any I/O module
4. **Writes a unit test** in the matching test file (`tests/test_fit_metrics.py` or
   `tests/test_risk_metrics.py`) with:
   - At least one closed-form assertion (exact expected value from manual calculation)
   - An edge-case test (e.g., zero variance, all-positive returns, n < min_obs)
   - Docstring explaining why the fixture produces that exact expected value
5. **Adds an entry to `.claude/skills/quant-metrics/SKILL.md`** under a new numbered
   section, with the formula, input shape, and any edge cases.

## Checklist before completing

- [ ] Function has no `import` of any IBKR or dashboard module
- [ ] Function docstring includes the formula and "daily return series, not prices"
- [ ] Unit test includes a closed-form assertion with the expected value explained
- [ ] Edge cases are tested (zero variance → `NaN`, not `inf`; etc.)
- [ ] SKILL.md updated with the new metric's section
- [ ] `python -m pytest tests/test_fit_metrics.py tests/test_risk_metrics.py -q` passes

## Pattern to follow

Look at `sharpe()` in `src/analytics/risk_metrics.py` and its tests in
`tests/test_risk_metrics.py` as the canonical example:
- frozen `@dataclass` result type where multiple values are returned
- scalar return type where a single number is returned
- `NaN` (not exception) for degenerate inputs
- exact numeric assertion in the test
