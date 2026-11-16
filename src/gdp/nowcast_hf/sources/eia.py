"""EIA weekly petroleum series (free, no key) for the nowcast.

Source: ``https://www.eia.gov/dnav/pet/hist_xls/<ID>w.xls`` (sheet "Data 1": row 2
holds the source key, data starts on row 3 as ``[Excel date, value]``). Dates are the
week-ending Friday.

Availability (controller ruling R4): ``available_from`` is the conservative
publication date and ``SeriesStore.asof(cutoff)`` keeps ``available_from < cutoff``
(strict). EIA normally releases on the Wednesday after week-ending (+5 days); a
federal-holiday week slips to Thursday (+6). ``available_from = week_ending + 7`` is a
safe bound for both, so a value is first usable at cutoff ``week_ending + 8`` and is
never used before publication.

Revisions. EIA revisions are rare. Each refresh stores the full history as fetched: the
history seeded on the first run is that day's file (earlier revisions are not known), and
from then on a changed value for a stored week is a new vintage, which the store's
revision clamp makes available only from the day it was fetched.

The raw .xls is snapshotted before it is parsed, so a format change keeps the payload.
"""
from __future__ import annotations

import io
import time
from datetime import date, timedelta

import pandas as pd
import requests

from gdp.nowcast_hf.budget import Deadline
from gdp.nowcast_hf.store import SeriesStore

EIA_SERIES = {
    "eia_gasoline_supplied": "WGFUPUS2",
    "eia_crude_stocks": "WCESTUS1",
    "eia_total_stocks": "WTTSTUS1",
}
_NAME_BY_ID = {v: k for k, v in EIA_SERIES.items()}
URL = "https://www.eia.gov/dnav/pet/hist_xls/{id}w.xls"
SOURCE = "eia"
AVAILABILITY_LAG_DAYS = 7
COLUMNS = ["series", "date", "value", "available_from"]


def _http_get(url: str, timeout: float = 60) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def available_from(week_ending: date) -> date:
    """Conservative publication date: week-ending Friday + 7 days (see module docstring)."""
    return week_ending + timedelta(days=AVAILABILITY_LAG_DAYS)


def parse_eia_xls(content: bytes, series_name: str) -> pd.DataFrame:
    """Parse an EIA history .xls payload into long rows (series, date, value, available_from)."""
    raw = pd.read_excel(io.BytesIO(content), sheet_name="Data 1", header=None, skiprows=3, engine="xlrd")
    raw = raw.iloc[:, :2]
    raw.columns = ["date", "value"]
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw = raw.dropna().sort_values("date")
    out = pd.DataFrame(
        {
            "series": series_name,
            "date": raw["date"].dt.date.to_numpy(),
            "value": raw["value"].astype(float).to_numpy(),
        }
    )
    out["available_from"] = [available_from(d) for d in out["date"]]
    return out[COLUMNS].reset_index(drop=True)


def fetch_eia(series_id: str, *, get=None) -> pd.DataFrame:
    """Full weekly history for one EIA series id. ``get(url) -> bytes`` is injectable."""
    get = get or _http_get
    return parse_eia_xls(get(URL.format(id=series_id)), _NAME_BY_ID.get(series_id, series_id))


def refresh_eia(store: SeriesStore, run_date: date, *, fetch: bool = True, get=None,
                budget_s: float | None = None, clock=time.monotonic) -> str | None:
    """Fetch every EIA series into the store. Never raises; returns an error string or None.

    One failing series does not block the others. A series not started within ``budget_s``
    seconds is an error (``BudgetExceeded``); request timeouts are cut to the time left.
    """
    if not fetch:
        return None
    deadline = Deadline(budget_s, clock)
    get = get or (lambda url: _http_get(url, timeout=deadline.timeout(60, SOURCE)))
    errors = []
    for name, sid in EIA_SERIES.items():
        try:
            deadline.check(SOURCE)
            content = get(URL.format(id=sid))
            store.snapshot_raw(SOURCE, content, f"{sid}.xls", run_date)
            frame = parse_eia_xls(content, name)
            if frame.empty:
                raise ValueError("no rows parsed")
            frame["first_seen"] = run_date.isoformat()
            store.upsert(SOURCE, frame)
        except Exception as exc:  # noqa: BLE001 - a weekly source outage must never fail the run
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return "; ".join(errors) or None
