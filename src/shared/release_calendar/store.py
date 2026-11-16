"""Shared multi-agency release calendar: last-good store, receipts, grouped warnings.

Parser call convention: every parser is called as ``parser(html, release_id_or_key)``
and returns ``list[Event]``. ``release_id_or_key`` is the source's ``'release_id'``
entry when it has one (BLS sources), otherwise the source key. Parsers named in
``SOURCES[key]['parser']`` live in ``shared.release_calendar.parsers``.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Callable, TypedDict

import pandas as pd
import requests

from inflation.data.release_calendar import _write, eastern, user_agent
from shared.paths import DATA_PROC

Event = TypedDict('Event', {'release_id': str, 'reference': str, 'at': str, 'source': str})

SOURCES: dict[str, dict] = {
    'bls_ppi': {'urls': ['https://www.bls.gov/schedule/news_release/ppi.htm'],
                'full_year': True, 'parser': 'parse_bls', 'release_id': 'ppi'},
    'bls_empsit': {'urls': ['https://www.bls.gov/schedule/news_release/empsit.htm'],
                   'full_year': True, 'parser': 'parse_bls', 'release_id': 'empsit'},
    'bls_jolts': {'urls': ['https://www.bls.gov/schedule/news_release/jolts.htm'],
                  'full_year': True, 'parser': 'parse_bls', 'release_id': 'jolts'},
    'bea': {'urls': ['https://www.bea.gov/news/schedule', 'https://www.bea.gov/news/schedule/next-year'],
            'full_year': True, 'parser': 'parse_bea',
            'optional': ['https://www.bea.gov/news/schedule/next-year']},
    # The undated list view holds the *next* year only; the current year's remainder is dated.
    'census': {'urls': ['https://www.census.gov/economic-indicators/calendar-listview-{year}.html',
                        'https://www.census.gov/economic-indicators/calendar-listview.html'],
               'full_year': True, 'parser': 'parse_census',
               # The dated page is gone or empty at a year boundary; the undated page carries on.
               'optional': ['https://www.census.gov/economic-indicators/calendar-listview-{year}.html']},
    'g17': {'urls': ['https://www.federalreserve.gov/releases/g17/release_dates.htm'],
            'full_year': True, 'parser': 'parse_g17'},
    'fomc': {'urls': ['https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'],
             'full_year': True, 'parser': 'parse_fomc'},
}
LABELS = {'bls_ppi': 'BLS PPI', 'bls_empsit': 'BLS Employment Situation', 'bls_jolts': 'BLS JOLTS',
          'bea': 'BEA', 'census': 'Census', 'g17': 'Fed G.17', 'fomc': 'FOMC'}
CACHE = DATA_PROC/'release_calendar.json'
RECEIPTS = DATA_PROC/'release_calendar_receipts'
STALE_DAYS = 7
COVERAGE_DAYS = 14


def load_store(path=CACHE) -> dict:
    empty = {'schema_version': 1, 'sources': {}}
    if not Path(path).exists(): return empty
    try:
        state = json.loads(Path(path).read_text())
        if state.get('schema_version') != 1: raise ValueError('Unsupported schema')
        for source in state['sources'].values():
            for event in source['events']: _validate(event)
        return state
    except (ValueError, KeyError, TypeError, AttributeError):
        empty['cache_warning'] = 'Release-calendar cache is invalid; starting from an empty calendar.'
        return empty


def _validate(event):
    for field in ('release_id', 'reference', 'at', 'source'):
        if not isinstance(event[field], str): raise ValueError('Invalid event')
    if pd.Timestamp(event['at']).tzinfo is None: raise ValueError('Event timezone missing')


def _key(event): return f"{event['release_id']}|{event['reference']}"


def _reason(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f'HTTP {exc.response.status_code}'
    return type(exc).__name__


def _default_parsers():
    from shared.release_calendar.parsers import REGISTRY
    return REGISTRY


def _merge(source_key, old, parsed, now):
    """Keep verified past events; parsed events win; resolve unlisted future events.

    A stored future event whose key is now listed at a different time is replaced
    (reported as rescheduled). One the parse no longer lists at all is retained for
    ``bls_*`` sources (the BLS page has omitted a real next release before) and
    otherwise dropped (reported as removed) when its year has parsed events;
    in a year no fetched page covers it is retained.
    """
    covered = {eastern(e['at']).year for e in parsed}
    listed = {_key(e): e for e in parsed}
    merged = {_key(e): e for e in old if pd.Timestamp(e['at']) <= now}
    merged.update(listed)
    retained, removed, rescheduled = [], [], []
    for event in old:
        k = _key(event)
        if pd.Timestamp(event['at']) <= now: continue
        if k in listed:
            if listed[k]['at'] != event['at']: rescheduled.append(k)
        elif source_key.startswith('bls_') or eastern(event['at']).year not in covered:
            merged[k] = event; retained.append(k)
        else: removed.append(k)
    ordered = sorted(merged.values(), key=lambda e: (pd.Timestamp(e['at']), _key(e)))
    return ordered, sorted(retained), sorted(removed), sorted(rescheduled)


def refresh_store(asof=None, *, fetch=True, path=CACHE, receipts=RECEIPTS, get=None, force=False,
                  parsers: dict[str, Callable[[str, str], list[Event]]] | None = None,
                  sources=None) -> tuple[dict, list[str]]:
    """Refresh each source at most once per ET day; never raises, keeps last-good on failure.

    ``fetch=False`` makes no requests and writes nothing. ``sources`` optionally
    restricts which source keys are refreshed.
    """
    now = eastern(asof if asof is not None else pd.Timestamp.now(tz='America/New_York'))
    state = deepcopy(load_store(path))
    if fetch:
        get = get or requests.get
        for key in (sources if sources is not None else SOURCES):
            spec = SOURCES[key]
            source = state['sources'].setdefault(key, {'events': []})
            last = source.get('last_attempt_at')
            # Once per ET day (not a rolling 24h: CI start times drift by hours).
            if not force and last and eastern(last) <= now and eastern(last).date() == now.date(): continue
            urls = [u.format(year=now.year) for u in spec['urls']]
            receipt = {'source': key, 'attempted_at': now.isoformat(), 'source_urls': urls}
            source['last_attempt_at'] = now.isoformat()
            try:
                parse = (parsers if parsers is not None else _default_parsers())[spec['parser']]
                parsed, digests, optional_errors, skipped = [], [], {}, []
                for template, url in zip(spec['urls'], urls):
                    optional = template in spec.get('optional', ())
                    try:
                        # user_agent() adds the BLS contact only for its 'cpi' kind, so BLS sources borrow it.
                        response = get(url, timeout=20, headers={'User-Agent': user_agent('cpi' if key.startswith('bls') else key)})
                        response.raise_for_status()
                        events = parse(response.text, spec.get('release_id', key))
                    except Exception as exc:
                        if not optional: raise
                        optional_errors[url] = _reason(exc); continue
                    parsed.extend(events); skipped.extend(getattr(events, 'skipped', []))
                    digests.append(hashlib.sha256(response.text.encode()).hexdigest())
                if not parsed: raise ValueError('No events parsed')
                for event in parsed: _validate(event)
                old = source['events']
                merged, retained, removed, rescheduled = _merge(key, old, parsed, now)
                before = {_key(e): e['at'] for e in old}; after = {_key(e): e['at'] for e in merged}
                changes = {k: {'before': before.get(k), 'after': after.get(k)}
                           for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)}
                source.update(events=merged, verified_at=now.isoformat())
                source.pop('last_error', None)
                receipt.update(status='ok', source_sha256=digests, parsed_events=parsed,
                               changes=changes, retained_unlisted=retained, removed_unlisted=removed,
                               rescheduled=rescheduled, optional_errors=optional_errors, skipped_rows=skipped)
            except Exception as exc:  # failures must never escape; reason is sanitized
                reason = _reason(exc)
                source['last_error'] = reason; receipt.update(status='failed', error=reason)
            name = now.strftime('%Y%m%dT%H%M%S%f')+'_'+key+'.json'
            _write(Path(receipts)/name, receipt)
        _write(path, {k: v for k, v in state.items() if k != 'cache_warning'})
    warnings = coverage_warnings(state, now)
    if state.get('cache_warning'): warnings.insert(0, state['cache_warning'])
    return state, warnings


def coverage_warnings(store, asof) -> list[str]:
    """At most one line per source: '<label> calendar: <issue>; <issue>.'"""
    now = eastern(asof); lines = []
    for key, source in store.get('sources', {}).items():
        issues = []
        if source.get('last_error'):
            issues.append(f"refresh failed ({source['last_error']}), keeping last verified dates")
        if source.get('verified_at'):
            age = (now-eastern(source['verified_at'])).total_seconds()/86400
            if age > STALE_DAYS: issues.append(f'not verified for {int(age)} days')
        spec = SOURCES.get(key, {})
        if spec.get('full_year') and source.get('events'):
            last = max(eastern(e['at']) for e in source['events'])
            if last < now+pd.Timedelta(days=COVERAGE_DAYS):
                issues.append(f'coverage ends {last.date()} (under {COVERAGE_DAYS} days)')
        if issues: lines.append(f"{LABELS.get(key, key)} calendar: {'; '.join(issues)}.")
    return lines


def events_between(store, start, end) -> list[Event]:
    """Events with start <= at < end, ordered by time."""
    start, end = eastern(start), eastern(end)
    found = [e for s in store.get('sources', {}).values() for e in s.get('events', [])
             if start <= eastern(e['at']) < end]
    return sorted(found, key=lambda e: (eastern(e['at']), _key(e)))
