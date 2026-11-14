import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from shared.release_calendar import store
from shared.release_calendar.store import (
    SOURCES, coverage_warnings, events_between, load_store, refresh_store)

NOW = pd.Timestamp('2026-11-14 09:00', tz='America/New_York')


class Resp:
    def __init__(self, text='<html/>', status=200):
        self.text = text; self.content = text.encode(); self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class Getter:
    def __init__(self, status=200):
        self.calls = []; self.status = status

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs)); return Resp(status=self.status)


def ev(release_id, reference, at, source='bls_ppi'):
    return {'release_id': release_id, 'reference': reference, 'at': at, 'source': source}


def only(key, fn):
    """Parsers for every source; only `key` is expected to be used."""
    return {SOURCES[k]['parser']: fn for k in SOURCES}


def run(tmp_path, parser, asof=NOW, get=None, force=False, key='bls_ppi', fetch=True):
    # Restrict to one source so request counts are predictable.
    return refresh_store(asof, fetch=fetch, path=tmp_path/'c.json', receipts=tmp_path/'r',
                         get=get or Getter(), force=force, parsers=only(key, parser),
                         sources=[key])


def test_sources_shape():
    assert set(SOURCES) == {'bls_ppi', 'bls_empsit', 'bls_jolts', 'bea', 'census', 'g17', 'fomc'}
    assert all(s['full_year'] for s in SOURCES.values())
    assert SOURCES['bls_ppi']['release_id'] == 'ppi'


def test_refresh_once_per_day_and_receipt_written(tmp_path):
    get = Getter()
    seen = []
    def parser(html, rid):
        seen.append(rid); return [ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')]
    run(tmp_path, parser, get=get)
    assert len(get.calls) == 1 and seen == ['ppi']
    assert len(list((tmp_path/'r').glob('*.json'))) == 1
    run(tmp_path, parser, asof=NOW + pd.Timedelta(hours=5), get=get)
    assert len(get.calls) == 1
    run(tmp_path, parser, asof=NOW + pd.Timedelta(hours=5), get=get, force=True)
    assert len(get.calls) == 2
    receipt = json.loads(sorted((tmp_path/'r').glob('*.json'))[0].read_text())
    assert receipt['status'] == 'ok' and receipt['source'] == 'bls_ppi'


def test_malformed_page_retains_last_good(tmp_path):
    good = [ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')]
    run(tmp_path, lambda h, r: good)
    def bad(h, r): raise ValueError('secret page contents')
    state, warnings = run(tmp_path, bad, asof=NOW + pd.Timedelta(days=2))
    src = state['sources']['bls_ppi']
    assert src['events'] == good and src['last_error'] == 'ValueError'
    receipts = [json.loads(p.read_text()) for p in sorted((tmp_path/'r').glob('*.json'))]
    assert receipts[-1]['status'] == 'failed' and 'secret' not in json.dumps(receipts[-1])
    assert any('refresh failed (ValueError)' in w for w in warnings)


def test_http_error_reason_sanitized(tmp_path):
    state, _ = run(tmp_path, lambda h, r: [], get=Getter(status=403))
    assert state['sources']['bls_ppi']['last_error'] == 'HTTP 403'


def test_any_url_failure_fails_source(tmp_path):
    urls = ['https://a.example/1', 'https://a.example/2']
    def get(url, **kw): return Resp(status=500 if url.endswith('2') else 200)
    parser = lambda h, r: [ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')]
    original = store.SOURCES['bls_ppi']['urls']
    store.SOURCES['bls_ppi']['urls'] = urls
    try:
        state, _ = run(tmp_path, parser, get=get)
    finally:
        store.SOURCES['bls_ppi']['urls'] = original
    assert state['sources']['bls_ppi']['last_error'] == 'HTTP 500'
    assert state['sources']['bls_ppi']['events'] == []


def test_past_events_preserved_future_replaced(tmp_path):
    past = ev('ppi', '2026-09', '2026-10-14T08:30:00-04:00')
    old_future = ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')
    run(tmp_path, lambda h, r: [past, old_future])
    new_future = ev('ppi', '2026-10', '2026-12-15T08:30:00-05:00')
    asof = pd.Timestamp('2026-12-01 09:00', tz='America/New_York')
    # The page no longer lists the past event.
    state, _ = run(tmp_path, lambda h, r: [new_future], asof=asof)
    assert state['sources']['bls_ppi']['events'] == [past, new_future]
    receipt = json.loads(sorted((tmp_path/'r').glob('*.json'))[-1].read_text())
    key = 'ppi|2026-10'
    assert receipt['changes'][key] == {'before': old_future['at'], 'after': new_future['at']}


def test_unlisted_future_event_retained_from_own_previous_state(tmp_path):
    a = ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')
    b = ev('ppi', '2026-11', '2027-01-14T08:30:00-05:00')
    run(tmp_path, lambda h, r: [a, b])
    state, _ = run(tmp_path, lambda h, r: [a], asof=NOW + pd.Timedelta(days=2))
    assert b in state['sources']['bls_ppi']['events']


def test_coverage_warning_under_14_days_only_for_full_year():
    def make(days, full_year=True):
        at = (NOW + pd.Timedelta(days=days)).isoformat()
        return {'schema_version': 1, 'sources': {'bls_ppi': {
            'events': [ev('ppi', '2026-10', at)], 'verified_at': NOW.isoformat()}}}
    lines = coverage_warnings(make(13), NOW)
    assert len(lines) == 1 and 'coverage ends' in lines[0]
    assert coverage_warnings(make(15), NOW) == []
    store.SOURCES['bls_ppi']['full_year'] = False
    try:
        assert coverage_warnings(make(13), NOW) == []
    finally:
        store.SOURCES['bls_ppi']['full_year'] = True


def test_warnings_grouped_one_line_per_source():
    at = (NOW + pd.Timedelta(days=3)).isoformat()
    s = {'schema_version': 1, 'sources': {'bls_ppi': {
        'events': [ev('ppi', '2026-10', at)],
        'verified_at': (NOW - pd.Timedelta(days=9)).isoformat(),
        'last_error': 'HTTP 403'}}}
    lines = [l for l in coverage_warnings(s, NOW) if l.startswith('BLS PPI')]
    assert len(lines) == 1
    d = (NOW + pd.Timedelta(days=3)).date()
    assert lines[0] == ('BLS PPI calendar: refresh failed (HTTP 403), keeping last verified dates; '
                        f'not verified for 9 days; coverage ends {d} (under 14 days).')


def test_no_fetch_makes_no_requests_or_writes(tmp_path):
    get = Getter()
    state, warnings = refresh_store(NOW, fetch=False, path=tmp_path/'c.json',
                                    receipts=tmp_path/'r', get=get)
    assert get.calls == [] and not (tmp_path/'c.json').exists() and not (tmp_path/'r').exists()


def test_corrupt_cache_loads_empty_with_warning(tmp_path):
    p = tmp_path/'c.json'; p.write_text('{nope')
    s = load_store(p)
    assert s['sources'] == {} and s['cache_warning']
    _, warnings = refresh_store(NOW, fetch=False, path=p, receipts=tmp_path/'r')
    assert s['cache_warning'] in warnings


def test_events_between(tmp_path):
    a = ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')
    b = ev('ppi', '2026-11', '2027-01-14T08:30:00-05:00')
    s = {'schema_version': 1, 'sources': {'bls_ppi': {'events': [b, a]}}}
    got = events_between(s, pd.Timestamp('2026-12-01', tz='America/New_York'),
                         pd.Timestamp('2026-12-31', tz='America/New_York'))
    assert got == [a]


def test_unlisted_future_event_in_covered_year_is_dropped(tmp_path):
    a = ev('ppi', '2026-10', '2026-12-11T08:30:00-05:00')
    b = ev('ppi', '2026-11', '2026-12-22T08:30:00-05:00')   # same year as a parsed event
    c = ev('ppi', '2026-12', '2027-01-14T08:30:00-05:00')   # year no parsed event covers
    run(tmp_path, lambda h, r: [a, b, c])
    state, _ = run(tmp_path, lambda h, r: [a], asof=NOW + pd.Timedelta(days=2))
    events = state['sources']['bls_ppi']['events']
    assert b not in events and c in events
    receipt = json.loads(sorted((tmp_path/'r').glob('*.json'))[-1].read_text())
    assert receipt['removed_unlisted'] == ['ppi|2026-11']
    assert receipt['retained_unlisted'] == ['ppi|2026-12']
    assert receipt['changes']['ppi|2026-11'] == {'before': b['at'], 'after': None}


def test_user_agent_contact_only_for_bls(tmp_path, monkeypatch):
    monkeypatch.setenv('BLS_CONTACT_EMAIL', 'ops@example.com')
    for key, expected in [('bls_ppi', 'macro-nowcast-calendar/1.0 (contact: ops@example.com)'),
                          ('fomc', 'macro-nowcast-calendar/1.0')]:
        get = Getter()
        run(tmp_path/key, lambda h, r: [ev('x', '1', '2026-12-11T08:30:00-05:00', key)], get=get, key=key)
        assert {kw['headers']['User-Agent'] for _, kw in get.calls} == {expected}


def test_default_parsers_and_year_derived_urls(tmp_path):
    fx = Path(__file__).parent/'fixtures'/'calendar'
    pages = {'calendar-listview-2026.html': 'census_2026.html', 'calendar-listview.html': 'census_next.html'}
    seen = []
    def get(url, **kwargs):
        seen.append(url)
        return Resp((fx/pages[url.rsplit('/', 1)[1]]).read_text())
    state, _ = refresh_store(NOW, path=tmp_path/'c.json', receipts=tmp_path/'r', get=get, sources=['census'])
    assert [u.rsplit('/', 1)[1] for u in seen] == list(pages)
    assert 'last_error' not in state['sources']['census']
    assert {e['release_id'] for e in state['sources']['census']['events']} == {'retail_sales', 'durables', 'housing_starts'}
    assert SOURCES['bea']['urls'][1].endswith('/news/schedule/next-year')
