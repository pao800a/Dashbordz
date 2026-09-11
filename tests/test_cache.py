"""Tests for src/data/cache.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache import BarCache, CacheKey, CacheMeta


# ── Fixtures ──────────────────────────────────────────────────────────────────


def make_bars(n: int = 30, start: str = "2023-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start, periods=n, name="date")
    closes = 100.0 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame({
        "open": closes * 0.99,
        "high": closes * 1.01,
        "low": closes * 0.98,
        "close": closes,
        "volume": rng.integers(1_000, 10_000, n).astype(float),
        "average": closes,
        "bar_count": rng.integers(100, 500, n).astype(float),
    }, index=dates)


KEY = CacheKey(symbol="AAPL", what_to_show="ADJUSTED_LAST")


@pytest.fixture()
def cache(tmp_path):
    return BarCache(tmp_path / "cache")


# ── CacheKey.slug ─────────────────────────────────────────────────────────────


def test_slug_is_deterministic():
    assert CacheKey("AAPL").slug() == CacheKey("AAPL").slug()


def test_slug_differs_for_different_keys():
    assert CacheKey("AAPL").slug() != CacheKey("MSFT").slug()


def test_slug_no_dots():
    slug = CacheKey("BRK.B").slug()
    assert "." not in slug


def test_slug_contains_symbol():
    assert "AAPL" in CacheKey("AAPL").slug()


# ── read / upsert ─────────────────────────────────────────────────────────────


def test_read_missing_returns_none(cache):
    assert cache.read(KEY) is None


def test_upsert_then_read(cache):
    df = make_bars(20)
    cache.upsert(KEY, df, source="mock")
    result = cache.read(KEY)
    assert result is not None
    assert len(result) == 20


def test_upsert_deduplicates(cache):
    df1 = make_bars(20, start="2023-01-02")
    df2 = make_bars(25, start="2023-01-02")   # overlaps by 20, 5 new rows
    cache.upsert(KEY, df1, source="mock")
    cache.upsert(KEY, df2, source="mock")
    result = cache.read(KEY)
    assert result is not None
    assert len(result) == 25


def test_upsert_new_wins_on_duplicate(cache):
    df1 = make_bars(10)
    cache.upsert(KEY, df1, source="mock")
    # Overwrite the first 10 rows with different close values
    df2 = df1.copy()
    df2["close"] = df2["close"] * 2.0
    cache.upsert(KEY, df2, source="mock")
    result = cache.read(KEY)
    # New values should win
    assert abs(result["close"].iloc[0] - df2["close"].iloc[0]) < 1e-9


def test_upsert_sorted_ascending(cache):
    df = make_bars(20)
    cache.upsert(KEY, df, source="mock")
    result = cache.read(KEY)
    assert result is not None
    assert result.index.is_monotonic_increasing


def test_upsert_creates_meta_file(cache):
    df = make_bars(10)
    cache.upsert(KEY, df, source="mock")
    meta_path = cache._meta_path(KEY)
    assert meta_path.exists()


# ── meta / coverage ───────────────────────────────────────────────────────────


def test_meta_contains_correct_fields(cache):
    df = make_bars(20)
    cache.upsert(KEY, df, source="yfinance", what_to_show_effective="ADJUSTED_LAST")
    m = cache.meta(KEY)
    assert m is not None
    assert m.symbol == "AAPL"
    assert m.source == "yfinance"
    assert m.what_to_show_effective == "ADJUSTED_LAST"
    assert m.n_rows == 20


def test_meta_missing_returns_none(cache):
    assert cache.meta(KEY) is None


def test_coverage_returns_first_and_last(cache):
    df = make_bars(20, start="2023-01-02")
    cache.upsert(KEY, df, source="mock")
    first, last = cache.coverage(KEY)
    assert first is not None
    assert last is not None
    assert first < last


def test_coverage_missing_returns_none_none(cache):
    first, last = cache.coverage(KEY)
    assert first is None
    assert last is None


# ── is_stale ──────────────────────────────────────────────────────────────────


def test_is_stale_missing_returns_true(cache):
    assert cache.is_stale(KEY, ttl_minutes=60)


def test_is_stale_fresh_entry_returns_false(cache):
    df = make_bars(10)
    cache.upsert(KEY, df, source="mock")
    # Freshly written — within TTL
    assert not cache.is_stale(KEY, ttl_minutes=720)


def test_is_stale_old_entry_returns_true(cache):
    df = make_bars(10)
    cache.upsert(KEY, df, source="mock")
    # Simulate time passing beyond TTL
    old_time = time.time() - 800 * 60  # 800 minutes ago
    # Override fetched_at in the meta file
    meta_path = cache._meta_path(KEY)
    with open(meta_path, encoding="utf-8") as f:
        d = json.load(f)
    from datetime import datetime, timezone, timedelta
    d["fetched_at"] = (
        datetime.now(timezone.utc) - timedelta(minutes=800)
    ).isoformat()
    # Also set last to a week ago so the date check doesn't save it
    d["last"] = "2020-01-01"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    assert cache.is_stale(KEY, ttl_minutes=720)


# ── clear ─────────────────────────────────────────────────────────────────────


def test_clear_removes_files(cache):
    df = make_bars(10)
    cache.upsert(KEY, df, source="mock")
    assert cache.read(KEY) is not None
    cache.clear(KEY)
    assert cache.read(KEY) is None
    assert cache.meta(KEY) is None


# ── stats ─────────────────────────────────────────────────────────────────────


def test_stats_empty_cache(cache):
    df = cache.stats()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0


def test_stats_one_entry(cache):
    df = make_bars(20)
    cache.upsert(KEY, df, source="mock")
    stats = cache.stats()
    assert len(stats) == 1
    assert stats.iloc[0]["symbol"] == "AAPL"


def test_stats_multiple_keys(cache):
    for sym in ["AAPL", "MSFT", "SPY"]:
        k = CacheKey(symbol=sym)
        cache.upsert(k, make_bars(10), source="mock")
    stats = cache.stats()
    assert len(stats) == 3


# ── normalisation ─────────────────────────────────────────────────────────────


def test_upsert_strips_timezone(cache):
    df = make_bars(10)
    df.index = df.index.tz_localize("America/New_York")
    cache.upsert(KEY, df, source="mock")
    result = cache.read(KEY)
    assert result is not None
    assert result.index.tz is None


def test_upsert_negative_volume_becomes_nan(cache):
    df = make_bars(5)
    df["volume"] = -1.0
    cache.upsert(KEY, df, source="mock")
    result = cache.read(KEY)
    assert result is not None
    assert result["volume"].isna().all()


def test_upsert_missing_required_col_raises(cache):
    df = make_bars(5).drop(columns=["close"])
    with pytest.raises(ValueError, match="close"):
        cache.upsert(KEY, df, source="mock")
