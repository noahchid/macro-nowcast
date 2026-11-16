"""TSA checkpoint throughput, archive only.

No nowcast row uses TSA (its config input has ``enabled: false``); the daily counts
are archived so a future task can evaluate them. Source: the public
``tsa.gov/travel/passenger-volumes[/<year>]`` HTML tables, fetched with a generic
browser-like User-Agent (no robot-check bypass, no contact details in headers).

Availability (controller ruling R4): ``available_from = date + 2`` is the conservative
publication date (TSA posts with a lag of about one business day). ``asof(cutoff)`` is
strict (``available_from < cutoff``), so a day is first usable at cutoff ``date + 3``.

Each page is snapshotted before it is parsed, so a format change keeps the payload.
"""
from __future__ import annotations

import re
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests

from gdp.nowcast_hf.budget import Deadline
from gdp.nowcast_hf.store import SeriesStore

SOURCE = "tsa"
SERIES = "tsa_throughput"
BASE_URL = "https://www.tsa.gov/travel/passenger-volumes"
FIRST_YEAR = 2019
AVAILABILITY_LAG_DAYS = 2
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
}
COLUMNS = ["series", "date", "value", "available_from"]
_ROW = re.compile(r"<td[^>]*>\s*(\d{1,2}/\d{1,2}/\d{4})\s*</td>\s*<td[^>]*>\s*([\d,]+)\s*</td>")


def _http_get(url: str, timeout: float = 60) -> bytes:
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def available_from(day: date) -> date:
    """Conservative publication date: the checkpoint date + 2 days."""
    return day + timedelta(days=AVAILABILITY_LAG_DAYS)


def parse_tsa_html(content: bytes | str) -> pd.DataFrame:
    text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
    rows = {}
    for d, n in _ROW.findall(text):
        rows[datetime.strptime(d, "%m/%d/%Y").date()] = float(n.replace(",", ""))
    days = sorted(rows)
    return pd.DataFrame(
        {
            "series": SERIES,
            "date": days,
            "value": [rows[d] for d in days],
            "available_from": [available_from(d) for d in days],
        }
    )[COLUMNS]


def _url(year: int | None) -> str:
    return BASE_URL if year is None else f"{BASE_URL}/{year}"


def fetch_tsa_year(year: int | None, *, get=None) -> pd.DataFrame:
    """Daily throughput for one calendar year (``None`` = the current-year landing page).

    ``get(url) -> bytes`` is injectable."""
    return parse_tsa_html((get or _http_get)(_url(year)))


def _target_years(store: SeriesStore, run_date: date) -> list[int | None]:
    """``None`` (the current-year landing page), every earlier year from ``FIRST_YEAR`` with
    no stored rows, and the previous year when the run is in January or its Dec 31 is not
    stored."""
    try:
        dates = set(store.asof(date(9999, 1, 1), SERIES)["date"])
    except Exception:  # noqa: BLE001 - an unreadable store backfills everything
        dates = set()
    have = {int(d[:4]) for d in dates}
    prev = run_date.year - 1
    years = [y for y in range(FIRST_YEAR, run_date.year) if y not in have]
    if prev >= FIRST_YEAR and prev not in years and (run_date.month == 1 or f"{prev}-12-31" not in dates):
        years.append(prev)
    return [None] + years


def refresh_tsa(store: SeriesStore, run_date: date, *, fetch: bool = True, get=None,
                budget_s: float | None = None, clock=time.monotonic) -> str | None:
    """Archive TSA throughput. Never raises; returns an error string or None.

    Fetches the current-year landing page every run, and backfills any earlier year
    (2019 onward) that the store has no rows for. The previous year is refetched whenever
    the run date is in January or the store lacks its December 31, so the last days of
    December (posted after the year turns) are not lost. A page not started within
    ``budget_s`` seconds is an error (``BudgetExceeded``).
    """
    if not fetch:
        return None
    deadline = Deadline(budget_s, clock)
    get = get or (lambda url: _http_get(url, timeout=deadline.timeout(60, SOURCE)))
    errors = []
    for year in _target_years(store, run_date):
        try:
            deadline.check(SOURCE)
            content = get(_url(year))
            tag = "current" if year is None else str(year)
            store.snapshot_raw(SOURCE, content, f"{tag}.html", run_date)  # kept even if parsing fails
            frame = parse_tsa_html(content)
            if frame.empty:
                raise ValueError("no rows parsed")
            frame["first_seen"] = run_date.isoformat()
            store.upsert(SOURCE, frame)
        except Exception as exc:  # noqa: BLE001 - archive-only source must never fail the run
            errors.append(f"{year or 'current'}: {type(exc).__name__}: {exc}")
    return "; ".join(errors) or None
