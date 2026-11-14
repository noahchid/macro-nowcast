import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from inflation.data import release_calendar as rc

CPI = '<table><tr><td>August 2026</td><td>Sep. 11, 2026</td><td>08:30 AM</td></tr><tr><td>September 2026</td><td>Oct. 14, 2026</td><td>08:30 AM</td></tr><tr><td>October 2026</td><td>Nov. 10, 2026</td><td>08:30 AM</td></tr></table>'
BEA = '<table><tr><th>Year 2026</th><th></th><th>Release</th></tr><tr><td><div>September 30</div><small>8:30 AM</small></td><td>News</td><td>Personal Income and Outlays, August 2026</td></tr><tr><td>October 29 8:30 AM</td><td>News</td><td>Personal Income and Outlays, September 2026</td></tr><tr><td>November 25 8:30 AM</td><td>News</td><td>Personal Income and Outlays, October 2026</td></tr><tr><td>December 23 8:30 AM</td><td>News</td><td>Personal Income and Outlays, November 2026</td></tr><tr><td>December 10 8:30 AM</td><td>News</td><td>Real Personal Consumption Expenditures by State, 2025</td></tr></table>'


def response(body,status=200):
    r=requests.Response();r.status_code=status;r._content=body.encode();return r


def test_official_rows_preserve_reference_month_time_and_dst():
    cpi=rc.parse_schedule(CPI,'cpi');pce=rc.parse_schedule(BEA,'pce')
    assert cpi['2026-08']=='2026-09-11T08:30:00-04:00'
    assert cpi['2026-10']=='2026-11-10T08:30:00-05:00'
    assert pce['2026-08']=='2026-09-30T08:30:00-04:00'
    assert len(pce)==4 and '2025' not in pce


def test_bea_january_uses_schedule_year_not_reference_year():
    html='<table><tr><th>Year 2027</th></tr><tr><td>January 29 8:30 AM</td><td>News</td><td>Personal Income and Outlays, December 2026</td></tr></table>'
    assert rc.parse_schedule(html,'pce')['2026-12']=='2027-01-29T08:30:00-05:00'


@pytest.mark.parametrize('html,kind', [('<html>Access denied</html>','cpi'),(CPI.replace('Oct. 14, 2026','Oct. 14, 2020'),'cpi'),(BEA.replace('Year 2026','Upcoming'),'pce')])
def test_invalid_or_empty_schedule_rejected(html,kind):
    with pytest.raises(ValueError): rc.parse_schedule(html,kind)


def test_failure_retains_last_verified_cpi_and_bea_refreshes_independently(tmp_path):
    seed=rc.load_state(tmp_path/'none')
    def get(url,**kwargs):
        return response('Access denied',403) if url==rc.URLS['cpi'] else response(BEA)
    state,warnings=rc.refresh('2026-09-17T16:00:00-04:00',path=tmp_path/'state.json',receipts=tmp_path/'receipts',get=get)
    assert state['sources']['cpi']['events']==seed['sources']['cpi']['events']
    assert state['sources']['cpi']['verified_at']==seed['sources']['cpi']['verified_at']
    assert any('HTTP 403' in w for w in warnings)
    assert state['sources']['pce']['verified_at']=='2026-09-17T16:00:00-04:00'
    assert len(list((tmp_path/'receipts').glob('*.json')))==2
    receipts=[json.loads(p.read_text()) for p in (tmp_path/'receipts').glob('*.json')]
    assert {r['status'] for r in receipts}=={'ok','failed'}
    # Attempts are rate-limited even after failure; no-fetch never accesses network.
    rc.refresh('2026-09-17T17:00:00-04:00',path=tmp_path/'state.json',receipts=tmp_path/'receipts',get=lambda *a,**k:pytest.fail('unexpected fetch'))
    rc.refresh('2026-09-20',fetch=False,path=tmp_path/'state.json',get=lambda *a,**k:pytest.fail('unexpected fetch'))


def test_rescheduling_applies_but_unlisted_future_releases_are_retained(tmp_path):
    # BLS's CPI page can omit the very next release (September 2026 on 2026-10-09)
    # while the BLS monthly schedule still lists it. Absence is not cancellation.
    page=CPI.replace('Oct. 14','Oct. 15').replace('<tr><td>October 2026</td><td>Nov. 10, 2026</td><td>08:30 AM</td></tr>','')
    state,_=rc.refresh('2026-09-17',path=tmp_path/'state.json',receipts=tmp_path/'receipts',get=lambda url,**k:response(page if url==rc.URLS['cpi'] else BEA))
    events=state['sources']['cpi']['events']
    assert events['2026-09'].startswith('2026-10-15')          # listed: rescheduled
    assert events['2026-10']=='2026-11-10T08:30:00-05:00'      # unlisted: retained
    r=next(json.loads(p.read_text()) for p in (tmp_path/'receipts').glob('*.json') if '_cpi' in p.name)
    assert r['changes']['2026-09']['after'].startswith('2026-10-15')
    assert '2026-10' in r['retained_unlisted'] and '2026-10' not in r['changes']
    assert '2025-11' in events


def test_seed_restores_a_future_release_lost_by_an_earlier_refresh(tmp_path):
    seed=rc.load_state(tmp_path/'none')
    damaged=json.loads(json.dumps(seed)); damaged['sources']['cpi']['events'].pop('2026-09')
    (tmp_path/'state.json').write_text(json.dumps(damaged))
    page=CPI.replace('<tr><td>September 2026</td><td>Oct. 14, 2026</td><td>08:30 AM</td></tr>','')
    state,_=rc.refresh('2026-10-09',path=tmp_path/'state.json',receipts=tmp_path/'receipts',force=True,
                       get=lambda url,**k:response(page if url==rc.URLS['cpi'] else BEA))
    assert state['sources']['cpi']['events']['2026-09']=='2026-10-14T08:30:00-04:00'


def test_stale_expired_and_corrupt_cache_surface_warnings(tmp_path):
    path=tmp_path/'state.json';path.write_text('broken')
    state=rc.load_state(path)
    assert state['cache_warning']
    warnings=rc.calendar_warnings(state,'2027-01-20')
    assert any('no upcoming' in w for w in warnings)
    assert any('not been verified' in w for w in warnings)


def test_live_imports_share_mutated_dictionary_and_publication_time():
    from inflation.data import calendar
    from inflation.nowcast import report, forecast_tracker
    old=rc.load_state(Path('/not/a/cache'))
    state=rc.load_state(Path('/not/a/cache'))
    state['sources']['cpi']['events']['2026-09']='2026-10-14T09:00:00-04:00'
    try:
        calendar.install_calendar_state(state)
        assert report.CPI_RELEASES is calendar.CPI_RELEASES
        assert forecast_tracker.CPI_RELEASES is calendar.CPI_RELEASES
        assert calendar.release_at('2026-09').hour==9
    finally: calendar.install_calendar_state(old)


def test_bls_request_carries_configured_contact_and_missing_contact_is_explained(tmp_path, monkeypatch):
    seen = {}
    def get(url, **kwargs):
        seen[url] = kwargs['headers']['User-Agent']
        if url == rc.URLS['cpi'] and 'contact:' not in seen[url]:
            return response('Access denied', 403)
        return response(CPI if url == rc.URLS['cpi'] else BEA)
    monkeypatch.delenv('BLS_CONTACT_EMAIL', raising=False)
    state, warnings = rc.refresh('2026-09-17T16:00:00-04:00', path=tmp_path/'a.json', receipts=tmp_path/'r', get=get)
    assert 'BLS_CONTACT_EMAIL' in state['sources']['cpi']['last_error']
    assert any('BLS_CONTACT_EMAIL' in w for w in warnings)
    monkeypatch.setenv('BLS_CONTACT_EMAIL', 'ops@example.com')
    state, warnings = rc.refresh('2026-09-17T16:00:00-04:00', path=tmp_path/'b.json', receipts=tmp_path/'r', get=get)
    assert seen[rc.URLS['cpi']] == 'macro-nowcast-calendar/1.0 (contact: ops@example.com)'
    assert 'contact:' not in seen[rc.URLS['pce']]   # the contact goes only to BLS
    assert 'last_error' not in state['sources']['cpi']


BEA_NEXT = '<table><tr><th>Year 2027</th><th></th><th>Release</th><th></th></tr><tr><td>January 28 8:30 AM</td><td>News</td><td>GDP (Advance Estimate), 4th Quarter and Year 2026</td><td></td></tr><tr><td>January 28 8:30 AM</td><td>News</td><td>Personal Income and Outlays, December 2026</td><td></td></tr></table>'


def _receipts(tmp_path, kind):
    return [json.loads(p.read_text()) for p in (tmp_path/'receipts').glob('*.json') if f'_{kind}.' in p.name]


def test_pce_merges_bea_next_year_page(tmp_path):
    served = []
    def get(url, **kwargs):
        served.append(url)
        return response({rc.URLS['cpi']: CPI, rc.URLS['pce']: BEA, rc.PCE_NEXT_YEAR: BEA_NEXT}[url])
    state, _ = rc.refresh('2026-11-14T09:00:00-05:00', path=tmp_path/'state.json', receipts=tmp_path/'receipts', get=get)
    assert rc.PCE_NEXT_YEAR == 'https://www.bea.gov/news/schedule/next-year' and rc.PCE_NEXT_YEAR in served
    assert state['sources']['pce']['events']['2026-12'] == '2027-01-28T08:30:00-05:00'
    assert state['sources']['pce']['source_url'] == rc.URLS['pce']
    assert 'next_year_error' not in _receipts(tmp_path, 'pce')[0]


def test_pce_next_year_failure_does_not_fail_refresh(tmp_path):
    def get(url, **kwargs):
        if url == rc.PCE_NEXT_YEAR: return response('nope', 500)
        return response(CPI if url == rc.URLS['cpi'] else BEA)
    state, _ = rc.refresh('2026-11-14T09:00:00-05:00', path=tmp_path/'state.json', receipts=tmp_path/'receipts', get=get)
    receipt = _receipts(tmp_path, 'pce')[0]
    assert receipt['status'] == 'ok' and receipt['next_year_error'] == 'HTTP 500'
    assert 'last_error' not in state['sources']['pce'] and '2026-12' not in state['sources']['pce']['events']


def _state_ending(days, asof):
    stamp = (pd.Timestamp(asof) + pd.Timedelta(days=days)).isoformat()
    month = (pd.Timestamp(asof) + pd.Timedelta(days=days)).strftime('%Y-%m')
    source = {'events': {month: stamp}, 'verified_at': pd.Timestamp(asof).isoformat(), 'source_url': 'u'}
    return {'sources': {'cpi': source}}


def test_coverage_threshold_is_14_days():
    asof = pd.Timestamp('2026-11-14 09:00', tz='America/New_York')
    assert not any('coverage' in w for w in rc.calendar_warnings(_state_ending(20, asof), asof))
    warnings = [w for w in rc.calendar_warnings(_state_ending(10, asof), asof) if 'coverage' in w]
    assert len(warnings) == 1 and 'coverage ends within 14 days; last scheduled release 2026-11-24.' in warnings[0]


def test_inflation_warnings_one_line_per_source():
    asof = pd.Timestamp('2026-11-14 09:00', tz='America/New_York')
    state = _state_ending(10, asof)
    state['sources']['cpi']['last_error'] = 'HTTP 500'
    state['sources']['cpi']['verified_at'] = (asof - pd.Timedelta(days=9)).isoformat()
    state['sources']['pce'] = _state_ending(20, asof)['sources']['cpi']
    lines = rc.calendar_warnings(state, asof)
    assert len(lines) == 2
    cpi = next(w for w in lines if w.startswith('CPI calendar: '))
    assert cpi.count('; ') >= 2 and cpi.endswith('.') and 'HTTP 500' in cpi and 'not been verified for 9 days' in cpi
    assert 'coverage ends within 14 days' in cpi
    assert not any('coverage' in w for w in lines if w.startswith('PCE'))
