"""New FRED inputs for the nowcast, with ALFRED vintages (free; the repo's existing FRED key).

* Capex surveys (Philly Fed, Empire State) and the weekly 30-year mortgage rate.
* Full-report fallback series for the advance indicators (ruling R7): BOPGTB goods
  balance, WHLSLRIMSA wholesale inventories, RETAILIMSA retail inventories. All three
  are in $ millions, the unit ``census_advance.advance_or_full_asof`` expects.

Backtests read ``VintageSource.snapshot(cutoff)``: every value is the latest vintage with
``realtime_start < cutoff`` (the same rule as ``select_vintage``). Live runs call
``refresh_fred_inputs``, which writes each vintage into the ``SeriesStore`` with
``available_from = realtime_start`` (ruling R4); ``asof(cutoff)`` is strict, so a value
released on D is first usable at D+1.

Market inputs (dollar, oil, NFCI, spreads, yield curve) are not refetched here.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from gdp.data.vintage_inputs import select_vintage
from gdp.nowcast_hf.store import SeriesStore
from shared.paths import ROOT
from shared.vintage import PaginatedALFRED, cache_receipt, normalize_releases, write_cache

SOURCE = "fred_inputs"
CACHE_DIR = ROOT / "results/backtest/gdp_nowcast/input_cache"

NEW_FRED = {
    "philly_capex": "CEFDFSA066MSFRBPHI",
    "empire_capex": "CEFDISA066MSFRBNY",
    "mortgage_30y": "MORTGAGE30US",
    # Full-report fallbacks for the advance indicators ($ millions, SA).
    "full_goods_balance": "BOPGTB",
    "full_wholesale_inventories": "WHLSLRIMSA",
    "full_retail_inventories": "RETAILIMSA",
}
# snapshot column -> column of advance_or_full_asof's full-report frame
FULL_REPORT_COLUMNS = {
    "full_goods_balance": "trade_balance",
    "full_wholesale_inventories": "wholesale_inventories",
    "full_retail_inventories": "retail_inventories",
}
OBSERVATION_START = "2004-01-01"


class VintageSource:
    """ALFRED release archives for ``NEW_FRED``, cached with the shared manifest rules
    (complete pagination, preserved missing values, sha256)."""

    def __init__(self, cache_dir: Path = CACHE_DIR, frames: dict | None = None):
        self.cache_dir = Path(cache_dir)
        self.series = dict(NEW_FRED)
        self.frames = {sid: normalize_releases(f) for sid, f in (frames or {}).items()}
        self.errors: dict[str, str] = {}
        for sid in self.series.values():
            path = self.cache_dir / f"{sid}.csv"
            if sid in self.frames or not path.exists():
                continue
            try:
                receipt = cache_receipt(path, sid, OBSERVATION_START)
                if receipt["status"] != "verified":
                    raise ValueError("Cache completeness unverified; fetch refresh required")
                self.frames[sid] = normalize_releases(pd.read_csv(path))
            except Exception as exc:  # noqa: BLE001 - recorded by class name only
                self.errors[sid] = type(exc).__name__

    def fetch(self, refresh: bool = False, fred=None) -> dict[str, str]:
        """Populate the cache; a failing series is recorded (class name only) and skipped."""
        fred = fred or PaginatedALFRED(observation_start=OBSERVATION_START)
        for sid in self.series.values():
            if sid in self.frames and not refresh:
                continue
            try:
                frame = fred.get_series_all_releases(sid)
                self.frames[sid] = normalize_releases(
                    write_cache(frame, self.cache_dir / f"{sid}.csv", sid, getattr(fred, "last_audit", {}))
                )
                self.errors.pop(sid, None)
            except Exception as exc:  # noqa: BLE001 - exception text may carry the API key
                self.errors[sid] = type(exc).__name__
        return dict(self.errors)

    def snapshot(self, cutoff) -> pd.DataFrame:
        """Values as published before ``cutoff``: one column per ``NEW_FRED`` name, indexed
        by observation date (month start for monthly series, week date for the mortgage
        rate). A series with no available vintage is an all-NaN column."""
        cols = {}
        for name, sid in self.series.items():
            f = self.frames.get(sid)
            if f is None:
                cols[name] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            else:
                cols[name] = select_vintage(f, cutoff)["value"].astype(float)
        out = pd.DataFrame(cols).sort_index()
        out.index.name = "date"
        return out


def full_report_frame(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Monthly full-report frame for ``advance_or_full_asof``: ``trade_balance``,
    ``wholesale_inventories``, ``retail_inventories`` ($ millions, month-start index),
    from a ``VintageSource.snapshot`` (already restricted to vintages before the cutoff)."""
    cols = list(FULL_REPORT_COLUMNS.values())
    present = {new: snapshot[old] for old, new in FULL_REPORT_COLUMNS.items() if old in snapshot}
    out = pd.DataFrame(present).reindex(columns=cols).astype(float)
    out.index = pd.to_datetime(out.index)
    out = out.resample("MS").last()
    out.index.name = None
    return out


def _store_frame(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for name, sid in NEW_FRED.items():
        f = frames.get(sid)
        if f is None or f.empty:
            continue
        parts.append(pd.DataFrame({"series": name, "date": f["date"], "value": f["value"].astype(float),
                                   "available_from": f["realtime_start"]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["series", "date", "value", "available_from"])


def refresh_fred_inputs(store: SeriesStore, run_date: date, *, fetch: bool = True, fred=None,
                        cache_dir: Path = CACHE_DIR) -> str | None:
    """Fetch ALFRED vintages for ``NEW_FRED`` and write each into the store
    (``available_from = realtime_start``, ``first_seen = run_date``). Never raises; returns
    an error string or None. One failing series does not block the others."""
    if not fetch:
        return None
    try:
        source = VintageSource(cache_dir)
        errors = source.fetch(refresh=True, fred=fred)
        frame = _store_frame(source.frames)
        if len(frame):
            frame["first_seen"] = run_date.isoformat()
            store.upsert(SOURCE, frame)
        return "; ".join(f"{sid}: {err}" for sid, err in errors.items()) or None
    except Exception as exc:  # noqa: BLE001 - a weekly source outage must never fail the run
        return f"fred_inputs: {type(exc).__name__}"
