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

import csv
import io
import re
import time
from datetime import date
from pathlib import Path

import pandas as pd

from gdp.data.vintage_inputs import select_vintage
from gdp.nowcast_hf.sources.census_advance import ALFRED_GRAPH_URL, ALFRED_LIST_URL, _http_get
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


VINTAGES_PER_REQUEST = 12
REQUEST_DELAY = 0.2


def fetch_keyless(sid: str, *, get=None, delay: float = REQUEST_DELAY,
                  observation_start: str = OBSERVATION_START, end: str | None = None):
    """Release events for one series from the public ALFRED graph CSV (no API key).

    The vintage dates come from the ALFRED series page (as in ``census_advance``); each
    graph-CSV column is one vintage's full series. A row is emitted only where an
    observation first appears or its value changes between consecutive vintages, with
    ``realtime_start`` = the vintage date. A "." after the observation has appeared is a
    withdrawn value and kept as NaN. Returns ``(frame, audit)``."""
    get = get or _http_get
    page = get(ALFRED_LIST_URL.format(sid=sid)).decode("utf-8", "replace")
    i = page.find('id="form_selected_vintage_dates"')
    j = page.find("</select>", i)
    if i < 0 or j < 0:
        raise ValueError("ALFRED vintage list not found")
    vint = sorted({v for v in re.findall(r'<option[^>]*value="([^"]*)"', page[i:j])
                   if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) and v >= observation_start})
    if not vint:
        raise ValueError("no ALFRED vintages")
    last: dict[str, float] = {}
    rows, requests_made = [], 0
    for k in range(0, len(vint), VINTAGES_PER_REQUEST):
        chunk = vint[k:k + VINTAGES_PER_REQUEST]
        if requests_made and delay:
            time.sleep(delay)
        url = ALFRED_GRAPH_URL.format(ids=",".join([sid] * len(chunk)), vintages=",".join(chunk))
        rd = list(csv.reader(io.StringIO(get(url).decode("utf-8", "replace"))))
        requests_made += 1
        if not rd or len(rd[0]) != len(chunk) + 1:
            raise ValueError("ALFRED graph CSV column count mismatch")
        vdates = []
        for name in rd[0][1:]:
            vd = name.rsplit("_", 1)[1]
            vdates.append(f"{vd[:4]}-{vd[4:6]}-{vd[6:]}")
        for r in rd[1:]:
            if r[0] < observation_start:
                continue
            for c, vd in enumerate(vdates, 1):
                cell = r[c] if c < len(r) else ""
                if cell in ("", "."):
                    if r[0] in last and not pd.isna(last[r[0]]):
                        last[r[0]] = float("nan")
                        rows.append((r[0], vd, float("nan")))
                    continue
                v = float(cell)
                if r[0] not in last or last[r[0]] != v:
                    last[r[0]] = v
                    rows.append((r[0], vd, v))
    frame = normalize_releases(pd.DataFrame(rows, columns=["date", "realtime_start", "value"]))
    end = end or str(pd.Timestamp.now().normalize().date())
    audit = {"fetch_path": "keyless", "api_pages": requests_made, "vintage_dates": len(vint),
             "observation_start": observation_start, "realtime_start": vint[0], "realtime_end": end,
             "pagination_complete": True, "raw_api_rows": len(rows)}
    return frame, audit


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

    def fetch(self, refresh: bool = False, fred=None, get=None, delay: float = REQUEST_DELAY) -> dict[str, str]:
        """Populate the cache; a failing series is recorded (class name only) and skipped.

        Uses the FRED API when a key is available; with no key, or when the API call
        raises, falls back to the keyless public ALFRED graph CSV (``fetch_path`` in the
        manifest says which)."""
        fred = fred or PaginatedALFRED(observation_start=OBSERVATION_START)
        for sid in self.series.values():
            if sid in self.frames and not refresh:
                continue
            try:
                frame = audit = None
                if getattr(fred, "api_key", True):
                    try:
                        frame = fred.get_series_all_releases(sid)
                        audit = dict(getattr(fred, "last_audit", {}), fetch_path="api")
                    except Exception:  # noqa: BLE001 - fall back to the keyless path
                        frame = None
                if frame is None:
                    frame, audit = fetch_keyless(sid, get=get, delay=delay)
                self.frames[sid] = normalize_releases(
                    write_cache(frame, self.cache_dir / f"{sid}.csv", sid, audit)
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
    out = out.resample("MS").last().dropna(how="all")
    out.index.name = None
    return out


def _store_frame(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for name, sid in NEW_FRED.items():
        f = frames.get(sid)
        if f is None or f.empty:
            continue
        f = f[f["value"].notna()]
        parts.append(pd.DataFrame({"series": name, "date": f["date"], "value": f["value"].astype(float),
                                   "available_from": f["realtime_start"]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["series", "date", "value", "available_from"])


def refresh_fred_inputs(store: SeriesStore, run_date: date, *, fetch: bool = True, fred=None,
                        cache_dir: Path = CACHE_DIR, get=None) -> str | None:
    """Fetch ALFRED vintages for ``NEW_FRED`` and write each into the store
    (``available_from = realtime_start``, ``first_seen = run_date``). Never raises; returns
    an error string or None. One failing series does not block the others."""
    if not fetch:
        return None
    try:
        source = VintageSource(cache_dir)
        errors = source.fetch(refresh=True, fred=fred, get=get)
        frame = _store_frame(source.frames)
        if len(frame):
            frame["first_seen"] = run_date.isoformat()
            store.upsert(SOURCE, frame)
        return "; ".join(f"{sid}: {err}" for sid, err in errors.items()) or None
    except Exception as exc:  # noqa: BLE001 - a weekly source outage must never fail the run
        return f"fred_inputs: {type(exc).__name__}"
