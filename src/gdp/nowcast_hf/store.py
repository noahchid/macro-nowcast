"""As-published series store for the nowcast sources.

One long CSV per source at ``root/series/<source>.csv`` with columns
``series, date, value, available_from, first_seen``. Rows are append-only: a
revised value is a new row with a later ``available_from`` (its vintage).

``available_from`` is the conservative ET publication date, supplied by the
caller. The store adjusts it in one case, the revision clamp: a changed value for a
(series, date) already stored is a revision, and its ``available_from`` becomes
``max(available_from, first_seen)``, so a revision is never visible to a cutoff before
it was fetched. New keys keep the caller's date. ``asof(cutoff)`` keeps rows with
``available_from < cutoff`` (strict, like ``select_vintage``), so a value
published on D is first usable at cutoff D+1.

Re-sending history is a no-op: an incoming row is skipped when its value equals the
latest stored vintage, or, for older rows of the incoming history, when the stored
file already holds the same (series, date, value) at the same or a later
``available_from`` (the identical vintage, or its clamped copy). So a source may pass
its full vintage history on every run. The newest incoming row per key is only
compared with the latest stored value, so the most recently fetched number always
wins (a revert under the same rule-based date is appended). ``first_published`` keeps
the first print per observation for later revision tests.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.nowcast_hf.config import DATA_DIR

COLUMNS = ["series", "date", "value", "available_from", "first_seen"]
SNAPSHOT_KEEP_DAYS = 400  # raw payloads older than this are pruned when a source snapshots


def _iso(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col).dt.strftime("%Y-%m-%d")


def _same(a: float, b: float) -> bool:
    """NaN equals NaN; floats compare robustly to a CSV round-trip."""
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    return bool(np.isclose(a, b, rtol=1e-12, atol=0.0))


def atomic_write(path: Path, data: bytes) -> None:
    """Write bytes to a temp file beside ``path`` and rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


_atomic_write = atomic_write  # kept for existing importers


class SeriesStore:
    def __init__(self, root: Path = DATA_DIR):
        self.root = Path(root)

    def _path(self, source: str) -> Path:
        return self.root / "series" / f"{source}.csv"

    def _read(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_csv(
            path, dtype={"series": str, "date": str, "available_from": str, "first_seen": str}
        )

    def upsert(self, source: str, frame: pd.DataFrame) -> int:
        """Append rows whose (series, date) is new or whose value differs from the latest
        stored vintage (a revert to an earlier value counts); return the count.

        An older row of the incoming history whose vintage is already stored is skipped:
        the stored file holds the same (series, date, value) with an ``available_from`` on
        or after the incoming one. That is the identical vintage, or the clamped copy of it
        (below), so re-sending a full vintage history appends nothing. The newest incoming
        row per key is compared only with the latest stored value, so the most recently
        fetched number always wins: a revert to an earlier value is appended even when the
        source gives it the same rule-based ``available_from`` as the original.

        Anti-look-ahead: if an incoming row's (series, date) already existed in the stored
        file before this call and its value differs from the latest stored vintage, its
        ``available_from`` becomes ``max(available_from, first_seen)``, so a revision is
        never visible to cutoffs before it was actually fetched. New keys, and several
        vintages of a new key inside one incoming frame, keep the caller's
        ``available_from`` unchanged (history backfills are not lagged)."""
        new = frame.copy()
        if "first_seen" not in new.columns:
            new["first_seen"] = datetime.now(timezone.utc).date().isoformat()
        new = new[COLUMNS].copy()
        new["series"] = new["series"].astype(str)
        new["value"] = new["value"].astype(float)
        for c in ("date", "available_from", "first_seen"):
            new[c] = _iso(new[c])
        new = new.sort_values(["available_from", "first_seen"], kind="stable").reset_index(drop=True)

        path = self._path(source)
        old = self._read(path)
        latest: dict[tuple[str, str], float] = {}
        stored: dict[tuple[str, str], list[tuple[float, str]]] = {}
        if len(old):
            old["value"] = old["value"].astype(float)
            ordered = old.sort_values(["available_from", "first_seen"], kind="stable")
            for r in ordered.itertuples():
                latest[(r.series, r.date)] = r.value
                stored.setdefault((r.series, r.date), []).append((r.value, r.available_from))
        existed = set(stored)
        newest = new.groupby(["series", "date"]).tail(1).index  # newest incoming row per key
        keep = []
        for r in new.itertuples():
            k = (r.series, r.date)
            if k in latest and _same(latest[k], r.value):
                continue
            # Older rows of a re-sent history are skipped when that vintage (or its clamped
            # copy) is already stored. The newest incoming row per key is never skipped this
            # way: the most recently fetched number always wins, even when it reverts to an
            # earlier value under the same rule-based available_from.
            if r.Index not in newest and any(
                    _same(v, r.value) and af >= r.available_from for v, af in stored.get(k, ())):
                continue
            latest[k] = r.value
            if k in existed and r.first_seen > r.available_from:
                new.at[r.Index, "available_from"] = r.first_seen
            keep.append(r.Index)
        new = new.loc[keep]
        if new.empty:
            return 0
        out = pd.concat([old, new], ignore_index=True)[COLUMNS]
        _atomic_write(path, out.to_csv(index=False).encode())
        return len(new)

    def latest_available(self, source: str) -> dict[tuple[str, str], str]:
        """``(series, date) -> `` the newest stored ``available_from`` (ISO) in ``source``."""
        old = self._read(self._path(source))
        if not len(old):
            return {}
        return old.groupby(["series", "date"])["available_from"].max().to_dict()

    def _all(self) -> pd.DataFrame:
        d = self.root / "series"
        frames = [self._read(p) for p in sorted(d.glob("*.csv"))] if d.exists() else []
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame(columns=COLUMNS)
        return pd.concat(frames, ignore_index=True)

    def asof(self, cutoff: date, series: str | None = None) -> pd.DataFrame:
        """Latest value per (series, date) among rows with available_from < cutoff."""
        df = self._all()
        if series is not None:
            df = df[df["series"] == series]
        df = df[df["available_from"] < pd.Timestamp(cutoff).strftime("%Y-%m-%d")]
        df = df.sort_values(["available_from", "first_seen"], kind="stable")
        df = df.drop_duplicates(["series", "date"], keep="last")
        return df.sort_values(["series", "date"]).reset_index(drop=True)[COLUMNS]

    def first_published(self, cutoff: date, series: str | None = None) -> pd.DataFrame:
        """First published value per (series, date) among rows with available_from < cutoff.

        ``asof`` serves the most recent (revised) number; this keeps the first print for
        later tests of how much revisions matter."""
        df = self._all()
        if series is not None:
            df = df[df["series"] == series]
        df = df[df["available_from"] < pd.Timestamp(cutoff).strftime("%Y-%m-%d")]
        df = df.sort_values(["available_from", "first_seen"], kind="stable")
        df = df.drop_duplicates(["series", "date"], keep="first")
        return df.sort_values(["series", "date"]).reset_index(drop=True)[COLUMNS]

    def last_obs(self, cutoff: date) -> dict[str, str]:
        df = self.asof(cutoff)
        return df.groupby("series")["date"].max().to_dict() if len(df) else {}

    def snapshot_raw(self, source: str, content: bytes, ext: str, run_date: date) -> Path:
        """Write the raw payload as root/snapshots/<source>/<run_date>.<ext>, atomically, then
        prune that source's snapshots older than ``SNAPSHOT_KEEP_DAYS`` (``prune_snapshots``)."""
        path = self.root / "snapshots" / source / f"{run_date:%Y-%m-%d}.{ext.lstrip('.')}"
        _atomic_write(path, content)
        try:
            self.prune_snapshots(source, run_date)
        except OSError:  # pruning is housekeeping; it must never fail a refresh
            pass
        return path

    def prune_snapshots(self, source: str, run_date: date, keep_days: int = SNAPSHOT_KEEP_DAYS) -> list[Path]:
        """Delete ``source``'s snapshot files dated more than ``keep_days`` before ``run_date``
        (by the ``YYYY-MM-DD`` name prefix; other files are left alone). Returns those removed."""
        d = self.root / "snapshots" / source
        if not d.is_dir():
            return []
        oldest = pd.Timestamp(run_date).date() - timedelta(days=keep_days)
        removed = []
        for p in sorted(d.iterdir()):
            try:
                day = date.fromisoformat(p.name[:10])
            except ValueError:
                continue
            if p.is_file() and day < oldest:
                p.unlink()
                removed.append(p)
        return removed
