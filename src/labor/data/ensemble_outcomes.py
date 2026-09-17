"""Refresh payroll release vintages only when released monthly data outruns them.

Outcome scoring must still enforce publication timing. This helper checks cache
coverage, never treats a revised monthly payroll change as a first-release value.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from shared.paths import DATA_PROC


def _today_ny():
    return datetime.now(ZoneInfo("America/New_York")).date()


def _validated(frame):
    if not {"date", "realtime_start", "value"} <= set(frame.columns):
        raise ValueError("Missing vintage columns")
    frame = frame.copy()
    for column in ("date", "realtime_start"):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError("Missing vintage dates")
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    if (frame.value.dropna() <= 0).any():
        raise ValueError("Nonpositive payroll level")
    if not np.isfinite(frame.value).any():
        raise ValueError("No finite payroll levels")
    if (frame.groupby(["date", "realtime_start"]).value.nunique(dropna=False) > 1).any():
        raise ValueError("Conflicting payroll vintages")
    return frame.drop_duplicates(["date", "realtime_start"]).sort_values(["date", "realtime_start"])


def _known(frame, cutoff):
    return frame[(frame.realtime_start <= cutoff) & (frame.date <= cutoff)]


def ensure_payroll_vintages(monthly, as_of, fetch_allowed=True, path=None):
    """Return expected/cachelast/stale/refreshed/warnings without routine pulls.

    Only a current New York date run may fetch. Backdated and no-fetch executions
    are read-only, including when a newer cache contains future vintages. Refresh
    uses the shared complete-history fetcher and atomically replaces a validated
    parquet; failed or incomplete pulls leave the previous bytes intact.
    """
    path = Path(path) if path is not None else DATA_PROC / "fed_vintages/PAYEMS.parquet"
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("America/New_York").tz_localize(None)
    cutoff = cutoff.normalize()
    expected = None
    if "nfp" in monthly and not monthly.empty:
        values = pd.to_numeric(monthly.nfp, errors="coerce")
        periods = pd.to_datetime(monthly.index).to_period("M").to_timestamp()
        eligible = np.isfinite(values.to_numpy()) & (periods < cutoff.to_period("M").start_time)
        if eligible.any():
            expected = periods[eligible].max()
    status = {"expected": str(expected.date()) if expected is not None else None,
              "cachelast": None, "stale": False, "refreshed": False, "warnings": []}
    cached = None
    if path.exists():
        try:
            from shared.vintage import read_cache
            cached = _validated(read_cache(path, 'PAYEMS'))
            known = _known(cached, cutoff)
            if not known.empty:
                status["cachelast"] = str(known.date.max().date())
        except Exception:
            status["warnings"].append("labor: payroll vintage cache could not be validated")
    if expected is None:
        return status
    status["stale"] = status["cachelast"] is None or pd.Timestamp(status["cachelast"]) < expected
    if not status["stale"]:
        return status
    if not fetch_allowed or cutoff.date() != _today_ny():
        status["warnings"].append("labor: payroll release vintages lag released monthly data; refresh deferred for no-fetch or non-current run")
        return status

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".PAYEMS-refresh-", suffix=".parquet", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        from fed.data import fetch_vintages
        fetch_vintages("PAYEMS", temporary, cutoff.date().isoformat(), refresh=True)
        refreshed = _validated(pd.read_parquet(temporary))
        known = _known(refreshed, cutoff)
        if known.empty or known.date.max() < expected:
            raise ValueError("Refreshed cache does not cover expected release")
        if cached is not None and refreshed.date.min() > cached.date.min():
            raise ValueError("Refreshed cache truncates observation history")
        if cached is not None:
            old_first = _known(cached, cutoff).groupby("date").realtime_start.min()
            new_first = known.groupby("date").realtime_start.min()
            if not old_first.index.isin(new_first.index).all() or (new_first.reindex(old_first.index) > old_first).any():
                raise ValueError("Refreshed cache loses initial-release history")
        # Both payroll levels must exist at the current month's first vintage.
        current = known[known.date == expected]
        previous = known[known.date == expected - pd.DateOffset(months=1)]
        if current.empty or previous[previous.realtime_start <= current.realtime_start.min()].empty:
            raise ValueError("Refreshed cache lacks paired initial-release payroll levels")
        # Retain missing events and the retrieval receipt after normalization.
        from shared.vintage import cache_receipt, write_cache
        receipt = cache_receipt(temporary, 'PAYEMS')
        receipt.pop('status', None)
        write_cache(refreshed, path, 'PAYEMS', receipt)
        status.update(cachelast=str(known.date.max().date()), stale=False, refreshed=True)
    except Exception:
        # Network exception strings can contain API URLs/credentials.
        status["warnings"].append("labor: payroll vintage refresh failed validation or retrieval; previous cache retained")
    finally:
        temporary.unlink(missing_ok=True)
        temporary.with_suffix('.manifest.json').unlink(missing_ok=True)
    return status
