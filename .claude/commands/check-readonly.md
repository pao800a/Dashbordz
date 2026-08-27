# /check-readonly

Scans the working tree for order-placement or account-modification API calls.
This is the manual complement to the pre-commit hook.

## What it does

Runs `.claude/hooks/no_orders.py --scan` over `src/`, `config/`, `tests/`, and
`notebooks/`, checking for any of the following patterns:

- `placeOrder`, `placeOrderAsync`
- `cancelOrder`, `cancelOrderAsync`
- `reqGlobalCancel`
- `whatIfOrder`, `whatIfOrderAsync`
- `exerciseOptions`
- `Order(`, `MarketOrder`, `LimitOrder`, `StopOrder`, `StopLimitOrder`
- `TrailStopOrder`, `bracketOrder`, `oneCancelsAll`
- `transmit=True`
- `from ib_async import ...Order` / `from ib_insync import ...Order`
- `reqIds`

Lines containing `# readonly-guard: allow` are exempt (the escape hatch is for the
guard infrastructure itself — `_backend.py`, `ReadOnlyIB._FORBIDDEN`, and this tool).

## Usage

```
/check-readonly
```

No arguments needed.

## Command to run

```bash
python .claude/hooks/no_orders.py --scan
```

Use `--strict` to exit non-zero (useful in CI):
```bash
python .claude/hooks/no_orders.py --scan --strict
```

## Also useful

Check only staged changes (same as the pre-commit hook):
```bash
python .claude/hooks/no_orders.py --staged
```

## Expected output

If the tree is clean:
```
(no output)
```

If violations are found:
```
[no_orders] VIOLATIONS (2 found):
  src/ibkr/connection.py:45  [\bplaceOrder\b]  ib.placeOrder(contract, order)
  src/ibkr/portfolio.py:88   [\bMarketOrder\b]  o = MarketOrder("BUY", 10)
```

Any violation means the project's hard read-only constraint has been broken.
Remove the offending code and rerun.
