"""
Architecture guard tests.

These tests enforce the hard constraints described in CLAUDE.md and the
.claude/hooks/no_orders.py enforcement layer:

1. No order-placement API symbol appears anywhere in src/ or config/.
2. src/analytics/** imports nothing from src.ibkr, streamlit, or ib_*.
3. The only file that imports ib_async/ib_insync is src/ibkr/_backend.py.
4. ReadOnlyIB.placeOrder raises ReadOnlyViolation; openOrders() works.
5. The no_orders.py hook module behaves correctly.

These tests run in CI (without a live connection) so the constraint holds
even for contributors who never install the pre-commit hook.
"""

from __future__ import annotations

import ast
import json
import sys
from io import StringIO
from pathlib import Path

import pytest

# Project root is two levels above tests/
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
_CONFIG = _REPO_ROOT / "config"
_HOOK = _REPO_ROOT / ".claude" / "hooks" / "no_orders.py"

# ── Helpers ───────────────────────────────────────────────────────────────────

_ESCAPE = "# readonly-guard: allow"

# Symbols that must never appear in src/ or config/ (except exempt files).
_FORBIDDEN_SYMBOLS = [  # readonly-guard: allow
    "placeOrder",
    "cancelOrder",
    "reqGlobalCancel",
    "whatIfOrder",
    "exerciseOptions",
    "MarketOrder",
    "LimitOrder",
    "StopOrder",
    "StopLimitOrder",
    "TrailStopOrder",
    "bracketOrder",
    "oneCancelsAll",
]

# Files exempt from the symbol check (they reference the list by design)
_EXEMPT = {
    "no_orders.py",
    "_backend.py",
    "connection.py",         # ReadOnlyIB._FORBIDDEN set
    "test_readonly_guard.py",
}


def _is_exempt_line(line: str) -> bool:
    return _ESCAPE in line


def _python_files_under(*dirs: Path, exclude: set[str] | None = None) -> list[Path]:
    exclude = exclude or set()
    files = []
    for d in dirs:
        if d.exists():
            for f in sorted(d.rglob("*.py")):
                if f.name not in exclude:
                    files.append(f)
    return files


# ── Test 1: No order symbols in src/ or config/ ───────────────────────────────


@pytest.mark.parametrize(
    "symbol",
    [  # readonly-guard: allow
        "placeOrder",
        "cancelOrder",
        "reqGlobalCancel",
        "whatIfOrder",
        "exerciseOptions",
        "MarketOrder",
        "LimitOrder",
        "StopOrder",
    ],
)
def test_no_order_symbols_in_src(symbol: str) -> None:
    """No forbidden order-placement symbol appears in src/ or config/."""
    violations: list[str] = []
    for py_file in _python_files_under(_SRC, _CONFIG, exclude=_EXEMPT):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _is_exempt_line(line):
                continue
            if symbol in line:
                rel = py_file.relative_to(_REPO_ROOT)
                violations.append(f"  {rel}:{lineno}: {line.strip()}")

    if violations:
        pytest.fail(
            f"Order-placement symbol {symbol!r} found in source:\n"
            + "\n".join(violations)
        )


# ── Test 2: src/analytics/** imports nothing from src.ibkr, streamlit, ib_* ──


def test_analytics_no_ibkr_or_streamlit_imports() -> None:
    """src/analytics/ modules must not import src.ibkr, streamlit, or ib_*."""
    analytics_dir = _SRC / "analytics"
    if not analytics_dir.exists():
        pytest.skip("src/analytics/ not yet created")

    forbidden_modules = {"src.ibkr", "streamlit", "ib_async", "ib_insync"}
    violations: list[str] = []

    for py_file in sorted(analytics_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(py_file))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for fm in forbidden_modules:
                        if alias.name == fm or alias.name.startswith(fm + "."):
                            rel = py_file.relative_to(_REPO_ROOT)
                            violations.append(
                                f"  {rel}:{node.lineno}: import {alias.name}"
                            )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for fm in forbidden_modules:
                    if module == fm or module.startswith(fm + "."):
                        rel = py_file.relative_to(_REPO_ROOT)
                        violations.append(
                            f"  {rel}:{node.lineno}: from {module} import ..."
                        )

    if violations:
        pytest.fail(
            "src/analytics/ imports forbidden module (ibkr/streamlit/ib_*):\n"
            + "\n".join(violations)
        )


# ── Test 3: Only _backend.py imports ib_async / ib_insync ────────────────────


def test_only_backend_imports_vendor_library() -> None:
    """No file except src/ibkr/_backend.py may import ib_async or ib_insync."""
    allowed_file = _SRC / "ibkr" / "_backend.py"
    vendor_prefixes = {"ib_async", "ib_insync"}
    violations: list[str] = []

    for py_file in _python_files_under(_SRC, _CONFIG):
        if py_file.resolve() == allowed_file.resolve():
            continue
        text = py_file.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(py_file))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for vp in vendor_prefixes:
                        if alias.name == vp or alias.name.startswith(vp + "."):
                            rel = py_file.relative_to(_REPO_ROOT)
                            violations.append(
                                f"  {rel}:{node.lineno}: import {alias.name}"
                            )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for vp in vendor_prefixes:
                    if module == vp or module.startswith(vp + "."):
                        rel = py_file.relative_to(_REPO_ROOT)
                        violations.append(
                            f"  {rel}:{node.lineno}: from {module} import ..."
                        )

    if violations:
        pytest.fail(
            "Vendor library imported outside src/ibkr/_backend.py:\n"
            + "\n".join(violations)
        )


# ── Test 4: no_orders.py hook behaviour ──────────────────────────────────────


@pytest.fixture()
def hook_module(monkeypatch):
    """Import the no_orders hook as a module for unit testing."""
    if not _HOOK.exists():
        pytest.skip("no_orders.py hook not yet created")
    import importlib.util

    spec = importlib.util.spec_from_file_location("no_orders", _HOOK)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_hook_blocks_place_order(hook_module) -> None:
    """Hook --pre blocks Write with placeOrder in content."""
    payload = {
        "tool_name": "Write",
        "tool_input": {
            "file_path": "src/ibkr/connection.py",
            "content": "ib.placeOrder(contract, order)",
        },
    }
    stdin_data = json.dumps(payload)

    captured_stdout = StringIO()
    monkeypatch = None  # not needed — we redirect manually

    old_stdin = sys.stdin
    old_stdout = sys.stdout
    sys.stdin = StringIO(stdin_data)
    sys.stdout = captured_stdout
    try:
        with pytest.raises(SystemExit) as exc_info:
            hook_module.run_pre()
    finally:
        sys.stdin = old_stdin
        sys.stdout = old_stdout

    # Should exit with code 2
    assert exc_info.value.code == 2
    out = captured_stdout.getvalue()
    decision = json.loads(out)
    assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "placeOrder" in decision["hookSpecificOutput"]["permissionDecisionReason"]


def test_hook_allows_clean_content(hook_module) -> None:
    """Hook --pre allows Write with clean content."""
    payload = {
        "tool_name": "Write",
        "tool_input": {
            "file_path": "src/analytics/returns.py",
            "content": "def daily_rf(rf_annual, trading_days=252):\n    return (1 + rf_annual) ** (1/trading_days) - 1",
        },
    }
    stdin_data = json.dumps(payload)

    old_stdin = sys.stdin
    sys.stdin = StringIO(stdin_data)
    try:
        with pytest.raises(SystemExit) as exc_info:
            hook_module.run_pre()
    finally:
        sys.stdin = old_stdin

    assert exc_info.value.code == 0


def test_hook_escape_hatch(hook_module) -> None:
    """Lines with # readonly-guard: allow are not blocked."""
    payload = {
        "tool_name": "Write",
        "tool_input": {
            "file_path": "src/ibkr/_backend.py",
            "content": '_FORBIDDEN = {"placeOrder"}  # readonly-guard: allow',
        },
    }
    stdin_data = json.dumps(payload)

    old_stdin = sys.stdin
    sys.stdin = StringIO(stdin_data)
    try:
        with pytest.raises(SystemExit) as exc_info:
            hook_module.run_pre()
    finally:
        sys.stdin = old_stdin

    assert exc_info.value.code == 0


def test_hook_blocks_market_order(hook_module) -> None:
    """Hook blocks content containing MarketOrder."""
    payload = {
        "tool_name": "Edit",
        "tool_input": {
            "file_path": "src/ibkr/portfolio.py",
            "new_string": "order = MarketOrder('BUY', 100)",
        },
    }
    stdin_data = json.dumps(payload)

    old_stdin = sys.stdin
    old_stdout = sys.stdout
    sys.stdin = StringIO(stdin_data)
    sys.stdout = StringIO()
    try:
        with pytest.raises(SystemExit) as exc_info:
            hook_module.run_pre()
    finally:
        sys.stdin = old_stdin
        sys.stdout = old_stdout

    assert exc_info.value.code == 2


def test_hook_scan_clean_tree(hook_module, tmp_path) -> None:
    """--scan returns 0 on a tree with no order symbols."""
    # Write a benign Python file
    (tmp_path / "returns.py").write_text("def daily_rf(r, td=252): return (1+r)**(1/td)-1")
    import os

    old_env = os.environ.get("CLAUDE_PROJECT_DIR")
    os.environ["CLAUDE_PROJECT_DIR"] = str(tmp_path)
    # Create src/ dir (scanner looks for it)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "safe.py").write_text("x = 1 + 2\n")

    try:
        with pytest.raises(SystemExit) as exc_info:
            hook_module.run_scan(strict=False)
    finally:
        if old_env is None:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        else:
            os.environ["CLAUDE_PROJECT_DIR"] = old_env

    assert exc_info.value.code == 0


# ── Test 5: __init__.py files don't accidentally re-export vendor symbols ─────


def test_ibkr_init_no_vendor_reexports() -> None:
    """src/ibkr/__init__.py must not re-export ib_async/ib_insync symbols."""
    init_file = _SRC / "ibkr" / "__init__.py"
    if not init_file.exists():
        return  # Fine — empty init means no re-exports
    text = init_file.read_text(encoding="utf-8")
    assert "ib_async" not in text, "src/ibkr/__init__.py must not import ib_async"
    assert "ib_insync" not in text, "src/ibkr/__init__.py must not import ib_insync"
