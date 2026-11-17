"""Nasdaq economic-calendar week fetch and the curated weekly release list.

The feed is unofficial: nothing here raises on HTTP or JSON problems. Quirk (verified
2026-11-14): the listing for ``date=D`` holds events released on D-1 (ET), so a Mon-Fri week
is fetched with query dates Tue..Sat. The ``gmt`` field is in fact Eastern clock time.

Quirk (seen 2026-11-16): for days not yet listed the feed answers HTTP 200 with ``data: null``
and status code 1002 "No record found". That is an empty day, not an outage: it is not cached
(so the next run asks again), the rest of the week is still fetched, and the days are named in
the returned notice.
"""
from datetime import date, timedelta
import json
from pathlib import Path
import re

import pandas as pd
import requests
import yaml

from inflation.data.release_calendar import _write, eastern, user_agent
from shared.paths import DATA_PROC

URL = 'https://api.nasdaq.com/api/calendar/economicevents?date={date}'
RELEASE_LIST = Path(__file__).with_name('weekly_releases.yaml')
BLANKS = {'', '&nbsp;'}
UNITS = {'pct': '%', 'k': 'K', 'm': 'M'}


def load_release_list(path=None) -> list[dict]:
    return yaml.safe_load(Path(path or RELEASE_LIST).read_text())


def _clean(value):
    value = None if value is None else str(value).strip()
    return None if value in BLANKS or value is None else value


def parse_value(s) -> float | None:
    """'0.4%'->0.4, '1,697K'->1697, '3.75M'->3.75, '-404.0B'->-404.0. Blank or unparseable -> None."""
    s = _clean(s)
    if s is None: return None
    match = re.fullmatch(r'(-?)\$?(-?)(\d+(?:\.\d+)?)[%KMBT]?', s.replace(',', ''))
    if not match or (match.group(1) and match.group(2)): return None    # '--5', '-$-5': not a number
    return float((match.group(1) or match.group(2)) + match.group(3))


def _rows(payload, query_date):
    et_date = (date.fromisoformat(query_date) - timedelta(days=1)).isoformat()
    rows = payload['data']['rows'] or []
    return [{'name': r['eventName'], 'et_date': et_date, 'time': _clean(r.get('gmt')),
             'actual': _clean(r.get('actual')), 'consensus': _clean(r.get('consensus')),
             'previous': _clean(r.get('previous'))}
            for r in rows if r.get('country') == 'United States']


def _read_cache(path):
    try: stored = json.loads(path.read_text())
    except (OSError, ValueError): return None, None
    if isinstance(stored, dict) and 'payload' in stored and 'fetched_at' in stored:
        return stored['payload'], pd.Timestamp(stored['fetched_at'])
    return stored, None      # a bare payload (a saved fixture) carries no fetch time


def _needs_fetch(fetched_at, query_date, now):
    if fetched_at is None: return True
    fetched_on = eastern(fetched_at).date()
    # Cache holds the event day (query_date - 1) in full once it was written on or after query_date;
    # such a past query date is final. Anything else is refetched once per ET day: CI start times
    # drift by hours, so a rolling 24h window would skip a day whose run starts earlier.
    if query_date < now.date() and fetched_on >= query_date: return False
    return fetched_on < now.date()


def _no_record(payload):
    """True for Nasdaq's 'No record found' answer (data null, status code 1002)."""
    if not isinstance(payload, dict) or payload.get('data') is not None: return False
    messages = (payload.get('status') or {}).get('bCodeMessage') or []
    return any(isinstance(m, dict) and m.get('code') == 1002 for m in messages)


def _days_text(days):
    """'Tue Nov 17', or 'Tue Nov 17 to Fri Nov 20' for consecutive days, comma-joined."""
    groups = []
    for day in sorted(days):
        if groups and (day - groups[-1][-1]).days == 1: groups[-1].append(day)
        else: groups.append([day])
    label = lambda d: f"{d:%a %b} {d.day}"
    return ', '.join(label(g[0]) if len(g) == 1 else f'{label(g[0])} to {label(g[-1])}' for g in groups)


def fetch_week(monday: date, *, fetch=True, cache_dir=DATA_PROC/'nasdaq_calendar', get=None, asof=None):
    """US rows for Mon-Fri of the week starting ``monday``, plus a notice string (or None).

    The notice names an outage (the first failed request; no more requests follow) and any
    days Nasdaq answered 'No record found' for while no cached listing exists."""
    now = eastern(asof if asof is not None else pd.Timestamp.now(tz='America/New_York'))
    cache_dir = Path(cache_dir)
    get = get or requests.get
    rows, error, unlisted = [], None, []
    stop = False                  # after the first failure no more requests; cached data is still read
    for offset in range(1, 6):
        query_date = monday + timedelta(days=offset)
        path = cache_dir/f'nasdaq_{query_date.isoformat()}.json'
        payload, fetched_at = _read_cache(path)
        if fetch and not stop and (payload is None or _needs_fetch(fetched_at, query_date, now)):
            try:
                response = get(URL.format(date=query_date.isoformat()), timeout=20,
                               headers={'Accept': 'application/json', 'User-Agent': user_agent('nasdaq')})
                response.raise_for_status()
                fresh = response.json()
                if _no_record(fresh):                          # not listed yet: keep any cache, ask again next run
                    if payload is None: unlisted.append(query_date - timedelta(days=1))
                else:
                    _rows(fresh, query_date.isoformat())      # validates the shape before caching
                    payload = fresh
                    _write(path, {'fetched_at': now.isoformat(), 'payload': payload})
            except Exception as exc:                           # unofficial feed: never raise
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                if error is None:
                    error = f'Nasdaq calendar unavailable for {query_date}: ' + (f'HTTP {status}' if status else f'{type(exc).__name__}: {exc}')
                stop = True
        if payload is None: continue
        try: rows.extend(_rows(payload, query_date.isoformat()))
        except (KeyError, TypeError): continue
    if unlisted:
        gap = f'Nasdaq had no listings for {_days_text(unlisted)}'
        error = gap if error is None else f'{error}; {gap}'
    return [r for r in rows if monday <= date.fromisoformat(r['et_date']) <= monday + timedelta(days=4)], error


def _fits(row, fmt):
    suffix = UNITS.get(fmt)
    if suffix is None: return True
    return any(v is not None and v.endswith(suffix) for v in (row['actual'], row['consensus'], row['previous']))


def match_rows(rows, release_list) -> dict[str, dict]:
    """Release id -> Nasdaq row, by exact name.

    Same-name duplicates (m/m vs y/y, % vs level) are resolved by the entry's unit, then by
    preferring a row with a non-blank consensus (the m/m row carries one, the y/y twin does not),
    and finally by payload order if that still does not settle it.
    """
    matched = {}
    for entry in release_list:
        names = set(entry['nasdaq_names'])
        candidates = [r for r in rows if r['name'] in names]
        fitting = [r for r in candidates if _fits(r, entry['format'])]
        pick = next((r for r in fitting if r['consensus'] is not None), fitting[0] if fitting else None)
        if pick is not None: matched[entry['id']] = pick
    return matched
