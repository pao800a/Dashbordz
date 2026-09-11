"""
Parquet bar cache with atomic writes and staleness detection.

Layout::

    {cache_dir}/bars/{what_to_show}/{bar_size}/{slug}.parquet
    {cache_dir}/bars/{what_to_show}/{bar_size}/{slug}.meta.json

The cache is intentionally placed outside OneDrive (default:
``%LOCALAPPDATA%\\Dashbordz\\cache``) to avoid cloud-sync of holdings data
and OneDrive file-lock issues with ``os.replace`` atomic writes.

Atomic write pattern: ``to_parquet(tmp)`` then ``os.replace(tmp, target)``.
This is safe on the same filesystem (POSIX atomic on NTFS).  A stray ``.tmp``
on read is deleted and logged.  The code retries once on ``PermissionError``
for anyone who overrides ``CACHE_DIR`` into a OneDrive-synced folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


# ── CacheKey ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CacheKey:
    """Identifies one bar series.  All fields are considered in the slug hash."""

    symbol: str
    sec_type: str = "STK"
    currency: str = "USD"
    exchange: str = "SMART"
    bar_size: str = "1 day"
    what_to_show: str = "ADJUSTED_LAST"
    use_rth: bool = True

    def slug(self) -> str:
        """Return a filesystem-safe, human-readable cache slug.

        Format: ``{SYMBOL}_{WHAT_TO_SHOW}_{USE_RTH}_{HASH8}``
        where HASH8 is the first 8 hex digits of the BLAKE2b hash of the full
        key tuple.  Collisions in the human-readable prefix are resolved by the
        hash suffix.
        """
        raw = (
            self.symbol,
            self.sec_type,
            self.currency,
            self.exchange,
            self.bar_size,
            self.what_to_show,
            str(self.use_rth),
        )
        digest = hashlib.blake2b(
            "|".join(raw).encode(), digest_size=4
        ).hexdigest()  # 8 hex chars

        # Sanitise symbol for filenames (e.g. BRK.B → BRK_B)
        safe_sym = self.symbol.replace(".", "_").replace("/", "_")
        rth_tag = "RTH" if self.use_rth else "ALL"
        return f"{safe_sym}_{self.what_to_show}_{rth_tag}_{digest}"


# ── CacheMeta ─────────────────────────────────────────────────────────────────


@dataclass
class CacheMeta:
    """Sidecar metadata stored alongside every parquet file."""

    schema_version: int
    symbol: str
    key: dict[str, Any]
    first: str            # ISO date string
    last: str             # ISO date string
    n_rows: int
    fetched_at: str       # ISO datetime string (UTC)
    source: str           # "ibkr" | "yfinance" | "mock"
    what_to_show_effective: str
    con_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "symbol": self.symbol,
            "key": self.key,
            "first": self.first,
            "last": self.last,
            "n_rows": self.n_rows,
            "fetched_at": self.fetched_at,
            "source": self.source,
            "what_to_show_effective": self.what_to_show_effective,
            "con_id": self.con_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CacheMeta":
        return cls(
            schema_version=d.get("schema_version", 1),
            symbol=d["symbol"],
            key=d["key"],
            first=d["first"],
            last=d["last"],
            n_rows=d["n_rows"],
            fetched_at=d["fetched_at"],
            source=d["source"],
            what_to_show_effective=d["what_to_show_effective"],
            con_id=d.get("con_id"),
        )


# ── BarCache ──────────────────────────────────────────────────────────────────


class BarCache:
    """Read/write cache for OHLCV bar DataFrames backed by parquet files.

    Args:
        cache_dir: Root directory for all cache files.
        clock: Injectable callable returning current time as float seconds
               since epoch (default: ``time.time``).  Override in tests.
    """

    _REQUIRED_COLS = {"open", "high", "low", "close", "volume"}
    _OPTIONAL_COLS = {"average", "bar_count"}
    _ALL_COLS = _REQUIRED_COLS | _OPTIONAL_COLS

    def __init__(self, cache_dir: Path | str, *, clock=time.time) -> None:
        self._root = Path(cache_dir)
        self._clock = clock

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _parquet_path(self, key: CacheKey) -> Path:
        return (
            self._root
            / "bars"
            / key.what_to_show
            / key.bar_size.replace(" ", "_")
            / f"{key.slug()}.parquet"
        )

    def _meta_path(self, key: CacheKey) -> Path:
        return self._parquet_path(key).with_suffix(".meta.json")

    @staticmethod
    def _validate_bars(df: pd.DataFrame) -> None:
        missing = BarCache._REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(f"Bars frame missing required columns: {missing}")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Bars frame must have a DatetimeIndex.")

    @staticmethod
    def _normalise(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure tz-naive, normalised to midnight, sorted, deduplicated."""
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.normalize()
        df = df.copy()
        df.index = idx
        df.index.name = "date"
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        # Cast numeric columns to float64
        for col in df.columns:
            if col in BarCache._ALL_COLS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # Map -1 volumes to NaN (IBKR sentinel)
        if "volume" in df.columns:
            df["volume"] = df["volume"].where(df["volume"] >= 0, other=float("nan"))
        return df

    # ── Public API ────────────────────────────────────────────────────────────

    def read(self, key: CacheKey) -> pd.DataFrame | None:
        """Read cached bars.  Returns ``None`` if the cache entry does not exist."""
        path = self._parquet_path(key)
        if not path.exists():
            return None
        # Clean up stray .tmp files
        tmp = path.with_suffix(".parquet.tmp")
        if tmp.exists():
            try:
                tmp.unlink()
                log.warning("Deleted stray tmp file: %s", tmp)
            except OSError:
                pass
        try:
            return pd.read_parquet(path)
        except Exception as exc:
            log.warning("Failed to read cache %s: %s", path, exc)
            return None

    def meta(self, key: CacheKey) -> CacheMeta | None:
        """Read the sidecar metadata.  Returns ``None`` if absent."""
        path = self._meta_path(key)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return CacheMeta.from_dict(json.load(f))
        except Exception as exc:
            log.warning("Failed to read meta %s: %s", path, exc)
            return None

    def coverage(self, key: CacheKey) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        """Return (first, last) dates in the cache, or (None, None) if absent."""
        m = self.meta(key)
        if m is None:
            return None, None
        try:
            return pd.Timestamp(m.first), pd.Timestamp(m.last)
        except Exception:
            return None, None

    def upsert(
        self,
        key: CacheKey,
        df: pd.DataFrame,
        *,
        source: str,
        what_to_show_effective: str | None = None,
        con_id: int | None = None,
    ) -> None:
        """Merge new bars into the cache (new rows win on duplicate dates).

        Steps:
          1. Validate and normalise ``df``.
          2. Read existing cached bars (if any).
          3. Concatenate, deduplicate (new wins), sort.
          4. Atomic write: ``to_parquet(tmp)`` → ``os.replace(tmp, target)``.
          5. Write sidecar JSON.
        """
        self._validate_bars(df)
        df_new = self._normalise(df)

        existing = self.read(key)
        if existing is not None:
            existing = self._normalise(existing)
            combined = pd.concat([existing, df_new])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = df_new

        path = self._parquet_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")

        try:
            combined.to_parquet(tmp)
            os.replace(tmp, path)
        except PermissionError:
            # OneDrive may hold a lock; retry once after a short wait
            time.sleep(0.5)
            combined.to_parquet(tmp)
            os.replace(tmp, path)

        # Write metadata sidecar
        first_date = combined.index.min()
        last_date = combined.index.max()
        meta = CacheMeta(
            schema_version=_SCHEMA_VERSION,
            symbol=key.symbol,
            key={
                "sec_type": key.sec_type,
                "currency": key.currency,
                "exchange": key.exchange,
                "bar_size": key.bar_size,
                "what_to_show": key.what_to_show,
                "use_rth": key.use_rth,
            },
            first=str(first_date.date()),
            last=str(last_date.date()),
            n_rows=len(combined),
            fetched_at=datetime.now(timezone.utc).isoformat(),
            source=source,
            what_to_show_effective=what_to_show_effective or key.what_to_show,
            con_id=con_id,
        )
        meta_path = self._meta_path(key)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, indent=2)

    def is_stale(
        self,
        key: CacheKey,
        *,
        ttl_minutes: float = 720.0,
        asof: float | None = None,
    ) -> bool:
        """Return True if the cache entry is missing or too old.

        The entry is considered fresh if:
          - It exists AND
          - ``fetched_at`` is within the last ``ttl_minutes`` OR
          - ``last`` date >= yesterday (i.e. it already has today's data).
        """
        m = self.meta(key)
        if m is None:
            return True

        now = asof if asof is not None else self._clock()
        try:
            fetched_ts = datetime.fromisoformat(m.fetched_at).timestamp()
        except Exception:
            return True

        age_minutes = (now - fetched_ts) / 60.0
        if age_minutes <= ttl_minutes:
            return False

        # Also check if last date is recent enough (today or yesterday)
        try:
            last_date = pd.Timestamp(m.last)
            today = pd.Timestamp.utcnow().normalize()
            if last_date >= today - timedelta(days=1):
                return False
        except Exception:
            pass

        return True

    def clear(self, key: CacheKey) -> None:
        """Delete cached parquet and meta files for ``key``."""
        for path in (self._parquet_path(key), self._meta_path(key)):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not delete %s: %s", path, exc)

    def stats(self) -> pd.DataFrame:
        """Return a summary DataFrame of all cached entries."""
        rows: list[dict] = []
        bars_root = self._root / "bars"
        if not bars_root.exists():
            return pd.DataFrame(columns=["symbol", "source", "first", "last", "n_rows", "size_kb"])

        for meta_file in bars_root.rglob("*.meta.json"):
            try:
                with open(meta_file, encoding="utf-8") as f:
                    d = json.load(f)
                parquet_file = meta_file.with_suffix("").with_suffix(".parquet")
                size_kb = parquet_file.stat().st_size / 1024 if parquet_file.exists() else 0.0
                rows.append({
                    "symbol": d.get("symbol", "?"),
                    "source": d.get("source", "?"),
                    "first": d.get("first", ""),
                    "last": d.get("last", ""),
                    "n_rows": d.get("n_rows", 0),
                    "size_kb": round(size_kb, 1),
                    "what_to_show_effective": d.get("what_to_show_effective", ""),
                })
            except Exception as exc:
                log.debug("Could not parse meta %s: %s", meta_file, exc)

        return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)
