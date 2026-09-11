"""
Single import point for ib_async.

ALL other modules must import the IBKR vendor library through this seam.
No order types are re-exported; the whitelist is intentionally minimal so
that ``test_readonly_guard.py`` can verify no order symbol leaks out.

If ``ib_async`` is not installed (e.g. the venv was set up without it or we
are running in MOCK mode), the symbols below are set to ``None`` and the
runtime will raise a clear ``ImportError`` only when a real connection is
actually attempted — never at import time.
"""

from __future__ import annotations

# readonly-guard: allow — this is the approved seam; no order types below
try:
    from ib_async import (  # readonly-guard: allow
        IB,
        BarData,
        Contract,
        ContractDetails,
        Position,
        PortfolioItem,
        Stock,
        util,
    )
    HAS_IB_ASYNC = True
except ImportError:
    IB = None  # type: ignore[assignment,misc]
    BarData = None  # type: ignore[assignment,misc]
    Contract = None  # type: ignore[assignment,misc]
    ContractDetails = None  # type: ignore[assignment,misc]
    Position = None  # type: ignore[assignment,misc]
    PortfolioItem = None  # type: ignore[assignment,misc]
    Stock = None  # type: ignore[assignment,misc]
    util = None  # type: ignore[assignment,misc]
    HAS_IB_ASYNC = False


def require_ib_async() -> None:
    """Raise a clear error if ib_async was not importable."""
    if not HAS_IB_ASYNC:
        raise ImportError(
            "ib_async is not installed.  Run:\n"
            "    pip install ib_async>=2.1.0\n"
            "or set BACKEND=mock to run without an IBKR connection."
        )


def load_backend(name: str) -> object:
    """Return the adapter class for the given backend name.

    Args:
        name: ``"ib_async"`` | ``"mock"``

    Returns:
        The adapter class (not instantiated).
    """
    if name == "mock":
        from src.ibkr.mock import MockIBAdapter
        return MockIBAdapter

    if name in ("ib_async", "ib_insync"):
        require_ib_async()
        from src.ibkr.connection import AsyncIBAdapter
        return AsyncIBAdapter

    raise ValueError(f"Unknown backend: {name!r}. Use 'ib_async' or 'mock'.")


__all__ = [
    "IB",
    "BarData",
    "Contract",
    "ContractDetails",
    "Position",
    "PortfolioItem",
    "Stock",
    "util",
    "HAS_IB_ASYNC",
    "require_ib_async",
    "load_backend",
]
