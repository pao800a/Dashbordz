"""
IBKR historical-data pacing governor.

IBKR enforces four rate limits simultaneously on historical-data requests:
  1. Identical requests must be spaced at least 15 s apart.
  2. Fewer than 6 requests per 2-second window.
  3. No more than 60 requests per rolling 10-minute window
     (BID_ASK what_to_show counts as 2 against this limit).
  4. No more than 5 simultaneous outstanding requests (we cap here at 5).

Reference: https://interactivebrokers.github.io/tws-api/historical_limitations.html

PacingGovernor is designed for injection of clock and sleeper so tests can
run the full schedule in milliseconds against a virtual clock.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import logging
import math
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Callable

log = logging.getLogger(__name__)

_JITTER_FRACTION = 0.05   # ±5% sleep jitter to avoid thundering-herd retries


@dataclasses.dataclass
class PacingStats:
    """Snapshot of pacing activity."""

    total_requests: int = 0
    total_wait_s: float = 0.0
    identical_waits: int = 0
    rate_2s_waits: int = 0
    rate_10m_waits: int = 0
    concurrent_waits: int = 0


class PacingGovernor:
    """Async context-manager-based rate limiter for IBKR historical-data requests.

    Usage::

        gov = PacingGovernor()
        async with gov.slot(fingerprint):
            bars = await ib.reqHistoricalDataAsync(...)

    Args:
        max_concurrent: Maximum simultaneous outstanding requests (IBKR max 50;
                        we default to 5 for safety).
        per_2s: Maximum requests in any 2-second window (IBKR limit: 6).
        per_10min: Maximum requests in any rolling 10-minute window (IBKR: 60).
        identical_gap_s: Minimum gap between identical requests (IBKR: 15 s).
        clock: Callable returning current time as a float (default:
               ``asyncio.get_event_loop().time`` at call time, or injectable
               virtual clock for tests).
        sleeper: Async callable ``(seconds: float) -> None`` (default:
                 ``asyncio.sleep``, injectable for tests).
    """

    def __init__(
        self,
        *,
        max_concurrent: int = 5,
        per_2s: int = 6,
        per_10min: int = 60,
        identical_gap_s: float = 15.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], object] | None = None,
    ) -> None:
        self._max_concurrent = max_concurrent
        self._per_2s = per_2s
        self._per_10min = per_10min
        self._identical_gap_s = identical_gap_s
        self._clock = clock or (lambda: asyncio.get_event_loop().time())
        self._sleeper = sleeper or asyncio.sleep

        # State
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._last_identical: dict[str, float] = {}
        self._recent_2s: deque[float] = deque()     # timestamps of last N requests
        self._recent_10m: deque[tuple[float, int]] = deque()  # (ts, weight)
        self._stats = PacingStats()
        self._lock = asyncio.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    @asynccontextmanager
    async def slot(
        self,
        fingerprint: str,
        bid_ask: bool = False,
    ) -> AsyncGenerator[None, None]:
        """Acquire a pacing slot for one historical-data request.

        Args:
            fingerprint: Unique key identifying this exact request (same symbol,
                         same range, same parameters).  Used to enforce the
                         15-second identical-request gap.
            bid_ask: If True, this request counts as 2 against the 10-min quota
                     (IBKR's rule for BID_ASK what_to_show).

        Yields control once all rate-limit conditions are satisfied.  The
        semaphore is held until the context exits, counting against the
        concurrent-request limit.
        """
        weight = 2 if bid_ask else 1

        # Acquire concurrency slot first (blocks if 5 already in flight)
        async with self._sem_with_stats():
            wait = await self._compute_wait(fingerprint, weight)
            if wait > 0:
                await self._sleeper(wait)
                self._stats.total_wait_s += wait

            # Record the request
            async with self._lock:
                now = self._clock()
                self._last_identical[fingerprint] = now
                self._recent_2s.append(now)
                self._recent_10m.append((now, weight))
                self._stats.total_requests += 1

            yield

    def stats(self) -> PacingStats:
        """Return a copy of the current pacing statistics."""
        return dataclasses.replace(self._stats)

    def reset_stats(self) -> None:
        self._stats = PacingStats()

    # ── Internal helpers ──────────────────────────────────────────────────────

    @asynccontextmanager
    async def _sem_with_stats(self) -> AsyncGenerator[None, None]:
        if self._semaphore.locked():
            self._stats.concurrent_waits += 1
        async with self._semaphore:
            yield

    async def _compute_wait(self, fingerprint: str, weight: int) -> float:
        """Compute required wait time given current pacing state."""
        async with self._lock:
            now = self._clock()
            self._evict_old(now)

            waits = []

            # Rule 1: identical-request gap
            last = self._last_identical.get(fingerprint)
            if last is not None:
                gap = now - last
                if gap < self._identical_gap_s:
                    w = self._identical_gap_s - gap
                    waits.append(w)
                    self._stats.identical_waits += 1

            # Rule 2: 6 per 2 s
            if len(self._recent_2s) >= self._per_2s:
                oldest_in_window = self._recent_2s[-(self._per_2s)]
                expires = oldest_in_window + 2.0
                if expires > now:
                    waits.append(expires - now)
                    self._stats.rate_2s_waits += 1

            # Rule 3: 60 per 10 min (weights sum)
            total_weight_10m = sum(w for _, w in self._recent_10m)
            if total_weight_10m + weight > self._per_10min:
                # We need to expire entries until we have room
                # The oldest entry in recent_10m will free up its weight at oldest_ts + 600
                if self._recent_10m:
                    oldest_ts = self._recent_10m[0][0]
                    expires = oldest_ts + 600.0
                    if expires > now:
                        waits.append(expires - now)
                        self._stats.rate_10m_waits += 1

            if not waits:
                return 0.0

            # Apply ±5% jitter to avoid synchronised retries
            base_wait = max(waits)
            import random as _random  # noqa: PLC0415
            jitter = _random.uniform(-_JITTER_FRACTION, _JITTER_FRACTION) * base_wait
            return max(0.0, base_wait + jitter)

    def _evict_old(self, now: float) -> None:
        """Remove timestamps that have fallen outside the tracking windows."""
        cutoff_2s  = now - 2.0
        cutoff_10m = now - 600.0
        while self._recent_2s and self._recent_2s[0] < cutoff_2s:
            self._recent_2s.popleft()
        while self._recent_10m and self._recent_10m[0][0] < cutoff_10m:
            self._recent_10m.popleft()
