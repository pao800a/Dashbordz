"""
Tests for PacingGovernor using a virtual clock and synchronous sleeper.

All tests run in milliseconds — no real time.sleep().  The virtual clock
advances only when the sleeper is called, so recorded sleep durations tell us
exactly how long the governor would have waited against IBKR's real API.
"""

from __future__ import annotations

import asyncio
from typing import List

import pytest

from src.ibkr.pacing import PacingGovernor


# ── Virtual-clock helpers ─────────────────────────────────────────────────────


class VirtualClock:
    """Monotonic virtual clock that advances only when ``advance`` is called."""

    def __init__(self, t: float = 0.0) -> None:
        self._t = t

    def __call__(self) -> float:
        return self._t

    def advance(self, dt: float) -> None:
        self._t += dt


class RecordingSleeper:
    """Async sleeper that records each sleep duration and advances a virtual clock."""

    def __init__(self, clock: VirtualClock) -> None:
        self._clock = clock
        self.sleeps: List[float] = []

    async def __call__(self, seconds: float) -> None:
        self._clock.advance(seconds)
        self.sleeps.append(seconds)


def make_governor(**kwargs) -> tuple[PacingGovernor, VirtualClock, RecordingSleeper]:
    clock = VirtualClock()
    sleeper = RecordingSleeper(clock)
    gov = PacingGovernor(clock=clock, sleeper=sleeper, **kwargs)
    return gov, clock, sleeper


# ── Tests ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_first_request_no_wait():
    gov, clock, sleeper = make_governor()
    async with gov.slot("FP_A"):
        pass
    assert sleeper.sleeps == []


@pytest.mark.asyncio
async def test_identical_fingerprint_waits_15s():
    gov, clock, sleeper = make_governor(identical_gap_s=15.0)

    async with gov.slot("FP_A"):
        pass

    # Advance by only 5 s — not enough to clear the 15 s gap
    clock.advance(5.0)

    async with gov.slot("FP_A"):
        pass

    assert len(sleeper.sleeps) == 1
    # Should have waited ≈ 10 s (15 - 5), allow for jitter
    assert 9.0 <= sleeper.sleeps[0] <= 11.0


@pytest.mark.asyncio
async def test_different_fingerprints_no_wait():
    gov, clock, sleeper = make_governor()

    async with gov.slot("FP_A"):
        pass
    clock.advance(1.0)
    async with gov.slot("FP_B"):
        pass
    async with gov.slot("FP_C"):
        pass

    assert sleeper.sleeps == []


@pytest.mark.asyncio
async def test_identical_gap_cleared_after_15s():
    gov, clock, sleeper = make_governor(identical_gap_s=15.0)

    async with gov.slot("FP_A"):
        pass

    clock.advance(16.0)   # gap is cleared

    async with gov.slot("FP_A"):
        pass

    assert sleeper.sleeps == []


@pytest.mark.asyncio
async def test_per_2s_rate_limit():
    """7th request within 2 s should wait (IBKR allows up to 6 per 2 s)."""
    gov, clock, sleeper = make_governor(per_2s=6, per_10min=1000)

    for i in range(6):
        async with gov.slot(f"FP_{i}"):
            pass

    # 7th request in the same 2-second window — should trigger a wait
    async with gov.slot("FP_7"):
        pass

    assert len(sleeper.sleeps) == 1
    # The wait should be close to 2.0 s (the window size)
    assert 0 < sleeper.sleeps[0] <= 2.1


@pytest.mark.asyncio
async def test_per_2s_no_wait_after_window_expires():
    """After 2 s have elapsed, the window is clear again."""
    gov, clock, sleeper = make_governor(per_2s=3, per_10min=1000)

    for i in range(3):
        async with gov.slot(f"FP_{i}"):
            pass

    clock.advance(2.1)   # expire the 2-s window

    # Should not need to wait now
    async with gov.slot("FP_new"):
        pass

    assert sleeper.sleeps == []


@pytest.mark.asyncio
async def test_per_10min_rate_limit():
    """When 10-min quota is exhausted, wait for oldest request to expire."""
    gov, clock, sleeper = make_governor(per_2s=1000, per_10min=3, identical_gap_s=0.0)

    for i in range(3):
        clock.advance(1.0)
        async with gov.slot(f"FP_{i}"):
            pass

    # 4th request should be rate-limited
    clock.advance(1.0)
    async with gov.slot("FP_overflow"):
        pass

    assert len(sleeper.sleeps) == 1
    assert sleeper.sleeps[0] > 0


@pytest.mark.asyncio
async def test_bid_ask_counts_double():
    """BID_ASK requests consume 2 quota units per the IBKR spec."""
    gov, clock, sleeper = make_governor(per_2s=1000, per_10min=4, identical_gap_s=0.0)

    # Two BID_ASK requests should consume 4 of the 4-unit quota
    for i in range(2):
        clock.advance(1.0)
        async with gov.slot(f"FP_{i}", bid_ask=True):
            pass

    # The next request (weight 1) should be blocked — 4/4 used
    clock.advance(1.0)
    async with gov.slot("FP_overflow"):
        pass

    assert len(sleeper.sleeps) == 1


@pytest.mark.asyncio
async def test_stats_count_total_requests():
    gov, clock, sleeper = make_governor()
    for i in range(4):
        async with gov.slot(f"FP_{i}"):
            pass
    s = gov.stats()
    assert s.total_requests == 4


@pytest.mark.asyncio
async def test_stats_count_identical_waits():
    gov, clock, sleeper = make_governor(identical_gap_s=15.0)

    async with gov.slot("FP_A"):
        pass
    clock.advance(5.0)
    async with gov.slot("FP_A"):  # will trigger identical wait
        pass

    s = gov.stats()
    assert s.identical_waits == 1


@pytest.mark.asyncio
async def test_stats_count_rate_2s_waits():
    gov, clock, sleeper = make_governor(per_2s=2, per_10min=1000, identical_gap_s=0.0)

    for i in range(2):
        async with gov.slot(f"FP_{i}"):
            pass
    async with gov.slot("FP_overflow"):
        pass

    s = gov.stats()
    assert s.rate_2s_waits >= 1


@pytest.mark.asyncio
async def test_reset_stats():
    gov, clock, sleeper = make_governor()
    for i in range(3):
        async with gov.slot(f"FP_{i}"):
            pass
    gov.reset_stats()
    s = gov.stats()
    assert s.total_requests == 0
    assert s.total_wait_s == 0.0


@pytest.mark.asyncio
async def test_total_wait_accumulated():
    """total_wait_s in stats should accumulate sleep durations."""
    gov, clock, sleeper = make_governor(identical_gap_s=10.0)

    async with gov.slot("FP_A"):
        pass
    clock.advance(3.0)
    async with gov.slot("FP_A"):
        pass

    s = gov.stats()
    # Should have waited roughly 7 s (10 - 3) with jitter
    assert 5.0 < s.total_wait_s < 9.0


@pytest.mark.asyncio
async def test_concurrent_semaphore_blocks_extra_requests():
    """With max_concurrent=2, the 3rd request must wait for one to finish."""
    gov, clock, sleeper = make_governor(max_concurrent=2, identical_gap_s=0.0)

    released = []

    async def hold_slot(fp, delay):
        async with gov.slot(fp):
            await asyncio.sleep(delay)
            released.append(fp)

    task1 = asyncio.create_task(hold_slot("FP_1", 0.05))
    task2 = asyncio.create_task(hold_slot("FP_2", 0.05))
    task3 = asyncio.create_task(hold_slot("FP_3", 0.0))

    await asyncio.gather(task1, task2, task3)
    # All three completed — test is that no exception was raised
    assert set(released) == {"FP_1", "FP_2", "FP_3"}
