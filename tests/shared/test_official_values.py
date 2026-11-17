from datetime import date, datetime
import json
from zoneinfo import ZoneInfo

import requests

from shared.release_calendar.nasdaq import load_release_list
from shared.release_calendar.official_values import (CALCS, fetch_official, observation_date,
                                                     official_cells)

ET = ZoneInfo('America/New_York')
LIST = load_release_list()
SPECS = {e['id']: e['fred'] for e in LIST if e.get('fred')}
RELEASE = datetime(2026, 11, 10, 8, 30, tzinfo=ET)
BEFORE, AFTER = datetime(2026, 11, 9, 15, 0, tzinfo=ET), datetime(2026, 11, 10, 15, 0, tzinfo=ET)
CPI = {'2026-08-01': 100.0, '2026-09-01': 100.6, '2026-10-01': 101.0024}


def test_release_list_fred_specs_are_well_formed():
    assert set(SPECS) == {'cpi', 'core_cpi', 'ppi', 'payrolls', 'unemployment', 'jolts', 'claims',
                          'retail_sales', 'gdp_advance', 'pce', 'durables', 'housing_starts', 'indpro', 'trade'}
    for spec in SPECS.values():
        assert spec['calc'] in CALCS and spec['id'].isupper()
        assert spec['calc'] == 'pct' or {'unit', 'digits'} <= set(spec)
    # ISM and UMich are not on FRED; GDP second/third revise an observation already out.
    assert not any(e.get('fred') for e in LIST if e['id'] in {'ism_manufacturing', 'ism_services', 'umich',
                                                              'gdp_second', 'gdp_third', 'fomc'})


def test_observation_date_for_each_reference_shape():
    assert observation_date('2026-10') == '2026-10-01'
    assert observation_date('2026Q4') == '2026-10-01' and observation_date('2026-Q3') == '2026-07-01'
    assert observation_date('2026-11-07') == '2026-11-07'
    assert observation_date(None) is None and observation_date('soon') is None


def test_pct_last_before_release_and_actual_after():
    assert official_cells(SPECS['cpi'], '2026-10', CPI, RELEASE, BEFORE) == ('0.6%', None)
    assert official_cells(SPECS['cpi'], '2026-10', CPI, RELEASE, AFTER) == ('0.6%', '0.4%')


def test_actual_never_shown_before_the_release_time():
    """Even if FRED somehow holds the observation, the row is not out until its release time."""
    assert official_cells(SPECS['cpi'], '2026-10', CPI, RELEASE, RELEASE.replace(minute=29))[1] is None


def test_released_but_not_yet_on_fred_leaves_actual_blank():
    early = {k: v for k, v in CPI.items() if k != '2026-10-01'}
    assert official_cells(SPECS['cpi'], '2026-10', early, RELEASE, AFTER) == ('0.6%', None)


def test_change_and_level_units():
    payrolls = {'2026-08-01': 159000.0, '2026-09-01': 158968.0, '2026-10-01': 159087.0}
    assert official_cells(SPECS['payrolls'], '2026-10', payrolls, RELEASE, AFTER) == ('-32K', '119K')
    starts = {'2026-09-01': 1307.0, '2026-10-01': 1311.0}
    assert official_cells(SPECS['housing_starts'], '2026-10', starts, RELEASE, AFTER) == ('1.307M', '1.311M')
    rate = {'2026-09-01': 4.4, '2026-10-01': 4.5}
    assert official_cells(SPECS['unemployment'], '2026-10', rate, RELEASE, AFTER) == ('4.4%', '4.5%')
    jolts = {'2026-09-01': 7227.0, '2026-10-01': 7670.0}
    assert official_cells(SPECS['jolts'], '2026-10', jolts, RELEASE, AFTER) == ('7.227M', '7.670M')
    trade = {'2026-09-01': -59613.0, '2026-10-01': -52480.0}
    assert official_cells(SPECS['trade'], '2026-10', trade, RELEASE, AFTER) == ('-59.6B', '-52.5B')


def test_weekly_claims_and_quarterly_gdp():
    claims = {'2026-10-31': 191000.0, '2026-11-07': 200000.0}
    assert official_cells(SPECS['claims'], '2026-11-07', claims, RELEASE, AFTER) == ('191K', '200K')
    gdp = {'2026-07-01': 4.3, '2026-10-01': 1.9}
    assert official_cells(SPECS['gdp_advance'], '2026Q4', gdp, RELEASE, BEFORE) == ('4.3%', None)
    assert official_cells(SPECS['gdp_advance'], '2026Q4', gdp, RELEASE, AFTER) == ('4.3%', '1.9%')


def test_a_gap_in_the_series_never_labels_an_older_period_as_last():
    """September housing starts delayed: August is not October's 'Last'."""
    starts = {'2026-08-01': 1290.0}
    assert official_cells(SPECS['housing_starts'], '2026-10', starts, RELEASE, BEFORE) == (None, None)
    gap = {'2026-07-01': 100.0, '2026-09-01': 100.6}                    # no August: September m/m unknown
    assert official_cells(SPECS['cpi'], '2026-10', gap, RELEASE, BEFORE) == (None, None)


def test_no_reference_or_no_series_is_blank_and_negative_zero_is_zero():
    assert official_cells(SPECS['cpi'], None, CPI, RELEASE, AFTER) == (None, None)
    assert official_cells(SPECS['cpi'], '2026-10', {}, RELEASE, AFTER) == (None, None)
    flat = {'2026-09-01': 100.0, '2026-10-01': 99.99}
    assert official_cells(SPECS['cpi'], '2026-10', flat, RELEASE, AFTER)[1] == '0.0%'


class Resp:
    def __init__(self, payload=None, status=200):
        self.payload, self.status_code = payload, status
    def raise_for_status(self):
        if self.status_code >= 400: raise requests.HTTPError(f'HTTP {self.status_code}', response=self)
    def json(self): return self.payload


def fred(asked, fail=()):
    def get(url, params=None, timeout=None):
        asked.append(params['series_id'])
        assert params['api_key'] == 'k' and params['file_type'] == 'json' and timeout
        if params['series_id'] in fail: return Resp(status=500)
        return Resp({'observations': [{'date': '2026-09-01', 'value': '100.6'},
                                      {'date': '2026-10-01', 'value': '.'}]})
    return get


ONE = [{'id': 'cpi', 'fred': {'id': 'CPIAUCSL', 'calc': 'pct'}},
       {'id': 'payrolls', 'fred': {'id': 'PAYEMS', 'calc': 'change', 'unit': 'K', 'digits': 0}},
       {'id': 'ism', 'fred': None}]


def test_fetch_writes_cache_and_skips_missing_values(tmp_path):
    asked, path = [], tmp_path/'fred.json'
    series, error = fetch_official(ONE, today=date(2026, 11, 16), cache_path=path, get=fred(asked), api_key='k')
    assert asked == ['CPIAUCSL', 'PAYEMS'] and error is None
    assert series == {'CPIAUCSL': {'2026-09-01': 100.6}, 'PAYEMS': {'2026-09-01': 100.6}}
    assert json.loads(path.read_text())['series'] == series


def test_failed_series_keeps_its_cached_copy_and_is_named(tmp_path):
    path = tmp_path/'fred.json'
    path.write_text(json.dumps({'fetched_at': '2026-11-15', 'series': {'PAYEMS': {'2026-08-01': 1.0}}}))
    series, error = fetch_official(ONE, today=date(2026, 11, 16), cache_path=path,
                                   get=fred([], fail={'PAYEMS'}), api_key='k')
    assert series['PAYEMS'] == {'2026-08-01': 1.0} and series['CPIAUCSL'] == {'2026-09-01': 100.6}
    assert error == 'FRED unavailable for PAYEMS (HTTP 500)'


def test_connection_error_stops_further_requests(tmp_path):
    asked = []
    def down(url, params=None, timeout=None):
        asked.append(params['series_id']); raise requests.ConnectionError('down')
    series, error = fetch_official(ONE, today=date(2026, 11, 16), cache_path=tmp_path/'f.json', get=down, api_key='k')
    assert asked == ['CPIAUCSL'] and series == {} and 'CPIAUCSL, PAYEMS' in error


def test_no_fetch_and_no_key_read_the_cache_only(tmp_path):
    path = tmp_path/'fred.json'
    path.write_text(json.dumps({'fetched_at': '2026-11-15', 'series': {'CPIAUCSL': {'2026-09-01': 2.0}}}))
    def never(*a, **k): raise AssertionError('no request expected')
    assert fetch_official(ONE, fetch=False, today=date(2026, 11, 16), cache_path=path, get=never) == (
        {'CPIAUCSL': {'2026-09-01': 2.0}}, None)
    series, error = fetch_official(ONE, today=date(2026, 11, 16), cache_path=path, get=never, api_key='')
    assert series == {'CPIAUCSL': {'2026-09-01': 2.0}} and 'FRED_API_KEY' in error
