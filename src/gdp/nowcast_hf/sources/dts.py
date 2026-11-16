"""Daily Treasury Statement (DTS) cash flows for the government row.

Source: the keyless Fiscal Data API ``accounting/dts/deposits_withdrawals_operating_cash``
(amounts in $ millions, ``transaction_today_amt``). Category names changed in 2023; each
series has regex aliases for the old and new taxonomy, and several old categories that map
to one series on a day are summed.

Availability (controller ruling R4): ``available_from`` is the conservative publication
date, the next business day after the record date (US federal holidays skipped). The
store's strict ``asof(cutoff)`` (``available_from < cutoff``) makes the value usable the
day after that.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from gdp.nowcast_hf.store import SeriesStore

SOURCE = "dts"
URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/"
    "accounting/dts/deposits_withdrawals_operating_cash"
)
FIELDS = "record_date,transaction_type,transaction_catg,transaction_today_amt"
PAGE_SIZE = 10000
MIN_PAGE_SIZE = 100
FIRST_DATE = date(2005, 10, 3)
OVERLAP_DAYS = 10
REFRESH_BUDGET_S = 90.0
SORT = "record_date,transaction_type,transaction_catg"
COLUMNS = ["series", "date", "value", "available_from"]

# (series, [regex aliases], transaction_type). Aliases are searched case-insensitively
# against ``transaction_catg`` of rows of that transaction type. Old (pre-2023) and new
# names are both listed; every old name below was seen in the live API.
CATEGORIES: list[tuple[str, list[str], str]] = [
    ("dts_federal_salaries", [r"Federal Salaries"], "Withdrawals"),
    ("dts_military_pay", [r"Military Active Duty Pay"], "Withdrawals"),
    ("dts_defense", [r"^Dept of Defense", r"^DoD - misc", r"Defense Vendor"], "Withdrawals"),
    ("dts_medicaid", [r"Grants to States for Medicaid", r"^Medicaid$"], "Withdrawals"),
    ("dts_withheld_taxes", [r"Withheld Individual/FICA"], "Deposits"),
]
SERIES = [s for s, _, _ in CATEGORIES]

_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())


def available_from(record_date: date) -> date:
    """Conservative publication date: the next business day after ``record_date``."""
    return (pd.Timestamp(record_date) + _BDAY).date()


def classify(transaction_type: str, catg: str | None) -> str | None:
    """The nowcast series a DTS row belongs to, or None."""
    for series, aliases, ttype in CATEGORIES:
        if transaction_type == ttype and catg and any(re.search(a, catg, re.I) for a in aliases):
            return series
    return None


class BudgetExceeded(Exception):
    """The refresh's total retry-time budget is spent."""


def _http_get(url: str, params: dict, *, deadline: float | None = None,
              clock=time.monotonic, sleep=time.sleep) -> dict:
    """GET with retries and backoff; raises after the last attempt or the deadline."""
    last: Exception | None = None
    for attempt in range(2):
        remaining = None if deadline is None else deadline - clock()
        if remaining is not None and remaining <= 0:
            raise BudgetExceeded("dts: time budget exhausted")
        try:
            timeout = 30 if remaining is None else max(1, min(30, remaining))
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            sleep(2 ** attempt)
    raise last  # type: ignore[misc]


def _pages(start: date, end: date, get, page_size: int) -> list[dict]:
    rows: list[dict] = []
    number = 1
    while True:
        params = {
            "fields": FIELDS,
            "filter": f"record_date:gte:{start:%Y-%m-%d},record_date:lte:{end:%Y-%m-%d}",
            # Unique-ish sort: ties on record_date alone can shift rows across pages.
            "sort": SORT,
            "page[size]": page_size,
            "page[number]": number,
        }
        payload = get(URL, params)
        rows += payload["data"]
        pages = int(payload.get("meta", {}).get("total-pages", 1) or 1)
        if number >= pages:
            return rows
        number += 1


def fetch_dts_rows(start: date, end: date, *, get=None) -> list[dict]:
    """Raw API rows, exact duplicates dropped (page-boundary overlap). If a page request
    fails, the range is retried with a smaller page size (the API times out on big queries)."""
    get = get or _http_get
    size = PAGE_SIZE
    while True:
        try:
            raw = _pages(start, end, get, size)
            break
        except BudgetExceeded:
            raise
        except Exception:
            if size <= MIN_PAGE_SIZE:
                raise
            size = max(MIN_PAGE_SIZE, size // 5)
    seen: set[tuple] = set()
    rows = []
    for r in raw:
        key = tuple(r.get(f) for f in FIELDS.split(","))
        if key not in seen:
            seen.add(key)
            rows.append(r)
    return rows


def aggregate_dts(raw: list[dict]) -> pd.DataFrame:
    """Long rows ``series, date, value`` ($ millions); unmatched categories dropped,
    several categories of one series on a day summed."""
    out = []
    for r in raw:
        series = classify(r["transaction_type"], r["transaction_catg"])
        if series is not None and r["transaction_today_amt"] not in (None, "null", ""):
            out.append((series, r["record_date"], float(r["transaction_today_amt"])))
    if not out:
        return pd.DataFrame(columns=["series", "date", "value"])
    df = pd.DataFrame(out, columns=["series", "date", "value"])
    df["date"] = pd.to_datetime(df["date"])
    return df.groupby(["series", "date"], as_index=False)["value"].sum()


def fetch_dts(start: date, end: date, *, get=None) -> pd.DataFrame:
    """Aggregated series rows for the range; ``get(url, params) -> dict`` is injectable."""
    return aggregate_dts(fetch_dts_rows(start, end, get=get))


def _with_availability(df: pd.DataFrame, first_seen: date | None) -> pd.DataFrame:
    df = df.copy()
    df["available_from"] = [available_from(d) for d in df["date"]]
    df["first_seen"] = df["available_from"] if first_seen is None else first_seen.isoformat()
    return df


def refresh_dts(store: SeriesStore, run_date: date, *, fetch: bool = True, get=None,
                budget_s: float = REFRESH_BUDGET_S, clock=time.monotonic, sleep=time.sleep) -> str | None:
    """Incremental fetch from the store's last date - 10 days; never raises.

    Total retry time is capped at ``budget_s``. Saves the raw API rows as a snapshot.
    Returns an error string or None. Nothing is fetched or written with ``fetch=False``."""
    if not fetch:
        return None
    deadline = clock() + budget_s
    inner = get or (lambda url, params: _http_get(url, params, deadline=deadline, clock=clock, sleep=sleep))

    def guarded(url, params):
        if clock() >= deadline:
            raise BudgetExceeded("dts: time budget exhausted")
        return inner(url, params)

    try:
        last = store.last_obs(date(9999, 1, 1))
        dts_last = [pd.Timestamp(v).date() for k, v in last.items() if k in SERIES]
        start = (max(dts_last) - timedelta(days=OVERLAP_DAYS)) if dts_last else run_date - timedelta(days=60)
        raw = fetch_dts_rows(start, run_date, get=guarded)
        store.snapshot_raw(SOURCE, json.dumps(raw).encode(), "json", run_date)  # before aggregating
        df = aggregate_dts(raw)
        if df.empty:
            return "dts: no matching rows returned"
        # first_seen = run_date: a revised value is never visible before it was fetched.
        store.upsert(SOURCE, _with_availability(df, run_date))
        return None
    except Exception as exc:  # noqa: BLE001 - a source outage must never fail the run
        return f"{type(exc).__name__}: {exc}"


def backfill_dts(store: SeriesStore, start: date = FIRST_DATE, *, end: date | None = None, get=None) -> int:
    """One-off history load in yearly pages; returns rows written.

    ``first_seen`` equals ``available_from`` so history is not lagged to the fetch date."""
    end = end or date.today()
    written = 0
    for year in range(start.year, end.year + 1):
        lo, hi = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        df = fetch_dts(lo, hi, get=get)
        if len(df):
            written += store.upsert(SOURCE, _with_availability(df, None))
    return written


def category_coverage(store: SeriesStore) -> pd.DataFrame:
    """Share of weekdays with a value, by year (rows) and series (columns)."""
    df = store.asof(date(9999, 1, 1))
    df = df[df["series"].isin(SERIES)]
    if df.empty:
        return pd.DataFrame(columns=SERIES)
    df["date"] = pd.to_datetime(df["date"])
    first, last = df["date"].min(), df["date"].max()
    out = {}
    for s in SERIES:
        have = df.loc[df["series"] == s, "date"]
        out[s] = {}
        for y in range(first.year, last.year + 1):
            lo, hi = max(first, pd.Timestamp(y, 1, 1)), min(last, pd.Timestamp(y, 12, 31))
            weekdays = pd.bdate_range(lo, hi)
            out[s][y] = have.isin(weekdays).sum() / len(weekdays) if len(weekdays) else float("nan")
    return pd.DataFrame(out)[SERIES]
